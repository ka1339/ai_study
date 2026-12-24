#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#define DRIVING_EXPORT __declspec(dllexport)
#else
#define DRIVING_EXPORT __attribute__((visibility("default")))
#endif

extern "C" int is_training_cancel_requested(int training_kind) noexcept;

extern "C"
{
struct DrivingSnapshot
{
    float x;
    float y;
    float heading_rad;
    float speed_mps;
    float longitudinal_acceleration_mps2;
    float lateral_acceleration_mps2;
    float yaw_rate_rad_s;
    float goal_x;
    float goal_y;
    float throttle;
    float reverse;
    float brake;
    float steering;
    float collision_force_n;
    float cumulative_force_n;
    float cumulative_impulse_ns;
    uint32_t obstacle_count;
    uint32_t steps;
    uint32_t collisions;
    uint32_t done;
    uint32_t success;
    float obstacle_x[64];
    float obstacle_y[64];
    float obstacle_radius[64];
};
}

namespace
{
constexpr float map_size = 100.0f;
constexpr float time_step = 0.1f;
constexpr int physics_substeps = 10;
constexpr float physics_time_step = time_step / physics_substeps;
constexpr float max_sensor_distance = 20.0f;
constexpr float vehicle_radius = 1.3f;
constexpr float front_axle_distance = 1.2f;
constexpr float rear_axle_distance = 1.5f;
constexpr float wheelbase = front_axle_distance + rear_axle_distance;
constexpr float steering_time_constant = 0.18f;
constexpr float tire_friction_coefficient = 0.9f;
constexpr float front_cornering_stiffness_n_rad = 65000.0f;
constexpr float rear_cornering_stiffness_n_rad = 70000.0f;
constexpr size_t sensor_count = 8;
constexpr size_t state_size = 9 + sensor_count;
constexpr size_t max_obstacles = 64;
constexpr int max_episode_steps = 500;
constexpr char metrics_header[] =
    "episode,seed,obstacle_count,goal_x_m,goal_y_m,mass_kg,steering_degrees,"
    "success,steps,collisions,cumulative_force_n,cumulative_impulse_ns";

struct Obstacle
{
    float x;
    float y;
    float radius;
};

struct Vehicle
{
    float mass_kg;
    float max_steering_degrees;
    float x = 8.0f;
    float y = 8.0f;
    float heading = 0.0f;
    float speed = 0.0f;
    float lateral_speed = 0.0f;
    float steering_angle = 0.0f;
    float longitudinal_acceleration = 0.0f;
    float lateral_acceleration = 0.0f;
    float yaw_rate = 0.0f;
};

struct Action
{
    float drive;
    float brake;
    float steering;
    std::array<float, 3> raw;
    float log_probability;
    float value;
};

struct StepResult
{
    float reward;
    bool done;
    bool success;
    float collision_force;
};

struct World
{
    Vehicle vehicle;
    float goal_x;
    float goal_y;
    std::vector<Obstacle> obstacles;
    uint32_t steps = 0;
    uint32_t collisions = 0;
    float collision_force_n = 0.0f;
    float cumulative_force_n = 0.0f;
    float cumulative_impulse_ns = 0.0f;
    float throttle = 0.0f;
    float reverse = 0.0f;
    float brake = 0.0f;
    float steering = 0.0f;
    bool done = false;
    bool success = false;

    World(uint32_t seed, int obstacle_count, float goal_x_value, float goal_y_value,
          float mass_kg, float steering_degrees)
        : vehicle{mass_kg, steering_degrees}, goal_x(goal_x_value), goal_y(goal_y_value)
    {
        std::mt19937 random(seed);
        std::uniform_real_distribution<float> position(4.0f, map_size - 4.0f);
        std::uniform_real_distribution<float> radius(1.2f, 3.0f);
        for (int index = 0; index < obstacle_count; ++index)
        {
            for (int attempt = 0; attempt < 256; ++attempt)
            {
                const float x = position(random);
                const float y = position(random);
                const float candidate_radius = radius(random);
                const float clearance = candidate_radius + 6.0f;
                const float start_distance = std::hypot(x - 8.0f, y - 8.0f);
                const float goal_distance = std::hypot(x - goal_x, y - goal_y);
                if (start_distance > clearance && goal_distance > clearance)
                {
                    obstacles.push_back({x, y, candidate_radius});
                    break;
                }
            }
            if (obstacles.size() != static_cast<size_t>(index + 1))
                throw std::runtime_error("장애물을 배치하지 못했습니다. 장애물 수를 줄여주세요.");
        }
        if (distance_to_goal() <= 3.0f)
        {
            done = true;
            success = true;
        }
    }

    float distance_to_goal() const
    {
        return std::hypot(goal_x - vehicle.x, goal_y - vehicle.y);
    }

    float speed_magnitude() const
    {
        return std::hypot(vehicle.speed, vehicle.lateral_speed);
    }

    float nearest_obstacle_distance() const
    {
        float nearest = max_sensor_distance;
        for (const auto &obstacle : obstacles)
        {
            nearest = std::min(
                nearest,
                std::max(0.0f, std::hypot(obstacle.x - vehicle.x, obstacle.y - vehicle.y) -
                                   obstacle.radius - vehicle_radius));
        }
        return nearest;
    }

    float ray_distance(float relative_angle) const
    {
        const float angle = vehicle.heading + relative_angle;
        const float dx = std::cos(angle);
        const float dy = std::sin(angle);
        float nearest = max_sensor_distance;

        const float wall_x = dx > 0.0f ? (map_size - vehicle.x) / dx
                                      : (dx < 0.0f ? -vehicle.x / dx : max_sensor_distance);
        const float wall_y = dy > 0.0f ? (map_size - vehicle.y) / dy
                                      : (dy < 0.0f ? -vehicle.y / dy : max_sensor_distance);
        nearest = std::min(nearest, std::max(0.0f, std::min(wall_x, wall_y)));

        for (const auto &obstacle : obstacles)
        {
            const float offset_x = obstacle.x - vehicle.x;
            const float offset_y = obstacle.y - vehicle.y;
            const float projected = offset_x * dx + offset_y * dy;
            const float perpendicular_squared =
                offset_x * offset_x + offset_y * offset_y - projected * projected;
            const float radius = obstacle.radius + vehicle_radius;
            const float discriminant = radius * radius - perpendicular_squared;
            if (discriminant < 0.0f)
                continue;
            const float distance = projected - std::sqrt(discriminant);
            if (distance >= 0.0f)
                nearest = std::min(nearest, distance);
        }
        return std::min(nearest, max_sensor_distance);
    }

    std::array<float, state_size> observation() const
    {
        const float delta_x = goal_x - vehicle.x;
        const float delta_y = goal_y - vehicle.y;
        const float cosine = std::cos(vehicle.heading);
        const float sine = std::sin(vehicle.heading);
        const float goal_forward = delta_x * cosine + delta_y * sine;
        const float goal_left = -delta_x * sine + delta_y * cosine;
        std::array<float, state_size> state{};
        state[0] = goal_forward / map_size;
        state[1] = goal_left / map_size;
        state[2] = speed_magnitude() / 30.0f;
        state[3] = vehicle.longitudinal_acceleration / 6.0f;
        state[4] = vehicle.lateral_acceleration / 6.0f;
        state[5] = vehicle.yaw_rate / 1.5f;
        state[6] = vehicle.mass_kg / 5000.0f;
        state[7] = vehicle.max_steering_degrees / 45.0f;
        state[8] = std::sin(vehicle.heading);
        constexpr std::array<float, sensor_count> sensor_angles{
            -1.5707963f, -1.0471976f, -0.5235988f, 0.0f,
            0.5235988f, 1.0471976f, 1.5707963f, 3.1415927f};
        for (size_t index = 0; index < sensor_count; ++index)
            state[9 + index] = ray_distance(sensor_angles[index]) / max_sensor_distance;
        return state;
    }

    StepResult step(float drive_value, float brake_value, float steering_value)
    {
        if (done)
            return {0.0f, true, success, 0.0f};

        const float drive = std::clamp(drive_value, -1.0f, 1.0f);
        throttle = std::max(drive, 0.0f);
        reverse = std::max(-drive, 0.0f);
        brake = std::clamp(brake_value, 0.0f, 1.0f);
        steering = std::clamp(steering_value, -1.0f, 1.0f);
        const float previous_distance = distance_to_goal();
        bool collided = false;
        float impact_speed = 0.0f;
        float initial_speed = vehicle.speed;
        const float target_steering_angle =
            steering * vehicle.max_steering_degrees * 0.0174532925f;
        const float front_normal_load =
            vehicle.mass_kg * 9.81f * rear_axle_distance / wheelbase;
        const float rear_normal_load =
            vehicle.mass_kg * 9.81f * front_axle_distance / wheelbase;
        const float yaw_inertia =
            vehicle.mass_kg * (front_axle_distance * front_axle_distance +
                               rear_axle_distance * rear_axle_distance) *
            0.5f;

        for (int substep = 0; substep < physics_substeps; ++substep)
        {
            const float safe_x = vehicle.x;
            const float safe_y = vehicle.y;
            const float safe_heading = vehicle.heading;
            const float speed_before_substep = vehicle.speed;
            const float travel_direction =
                std::abs(vehicle.speed) > 0.05f
                    ? std::copysign(1.0f, vehicle.speed)
                    : (reverse > throttle ? -1.0f : 1.0f);
            vehicle.steering_angle +=
                (target_steering_angle - vehicle.steering_angle) *
                physics_time_step / steering_time_constant;

            const float tire_response =
                std::clamp(std::hypot(vehicle.speed, vehicle.lateral_speed), 0.0f, 1.0f);
            const float front_slip_angle =
                std::remainder(
                    vehicle.steering_angle -
                        std::atan2(vehicle.lateral_speed +
                                       front_axle_distance * vehicle.yaw_rate,
                                   vehicle.speed),
                    3.1415926536f);
            const float rear_slip_angle =
                std::remainder(
                    -std::atan2(vehicle.lateral_speed -
                                    rear_axle_distance * vehicle.yaw_rate,
                                vehicle.speed),
                    3.1415926536f);
            const float max_front_tire_force =
                tire_friction_coefficient * front_normal_load;
            const float max_rear_tire_force =
                tire_friction_coefficient * rear_normal_load;
            const float front_tire_force = std::clamp(
                travel_direction * front_cornering_stiffness_n_rad * tire_response *
                    front_slip_angle,
                -max_front_tire_force, max_front_tire_force);
            const float rear_tire_force = std::clamp(
                travel_direction * rear_cornering_stiffness_n_rad * tire_response *
                    rear_slip_angle,
                -max_rear_tire_force, max_rear_tire_force);
            const float lateral_tire_force =
                front_tire_force * std::cos(vehicle.steering_angle) + rear_tire_force;
            const float total_tire_grip =
                tire_friction_coefficient * vehicle.mass_kg * 9.81f;
            const float available_longitudinal_force = std::sqrt(std::max(
                0.0f, total_tire_grip * total_tire_grip -
                          lateral_tire_force * lateral_tire_force));

            const float rolling_resistance =
                std::abs(vehicle.speed) > 0.05f
                    ? 0.015f * vehicle.mass_kg * 9.81f *
                          std::copysign(1.0f, vehicle.speed)
                    : 0.0f;
            const float aerodynamic_drag =
                0.42f * vehicle.speed * std::abs(vehicle.speed);
            const float drive_force =
                std::min(6000.0f * throttle + 3500.0f * reverse,
                         available_longitudinal_force);
            const float brake_force =
                travel_direction *
                std::min(12000.0f * brake, available_longitudinal_force);
            const float longitudinal_force =
                (reverse > throttle ? -drive_force : drive_force) -
                brake_force - rolling_resistance - aerodynamic_drag;
            const float safe_longitudinal_force =
                std::abs(vehicle.speed) < 0.05f && brake > 0.0f
                    ? (reverse > throttle ? std::min(longitudinal_force, 0.0f)
                                          : std::max(longitudinal_force, 0.0f))
                    : longitudinal_force;
            const float longitudinal_acceleration =
                std::clamp(safe_longitudinal_force / vehicle.mass_kg, -8.0f, 3.5f);
            const float lateral_force_acceleration =
                lateral_tire_force / vehicle.mass_kg;
            const float lateral_velocity_acceleration =
                lateral_force_acceleration - vehicle.speed * vehicle.yaw_rate;
            const float yaw_acceleration =
                (front_axle_distance * front_tire_force *
                     std::cos(vehicle.steering_angle) -
                 rear_axle_distance * rear_tire_force) /
                yaw_inertia;

            vehicle.speed = std::clamp(
                vehicle.speed + longitudinal_acceleration * physics_time_step,
                -8.0f, 30.0f);
            vehicle.lateral_speed = std::clamp(
                vehicle.lateral_speed + lateral_velocity_acceleration * physics_time_step,
                -12.0f, 12.0f);
            vehicle.yaw_rate = std::clamp(
                vehicle.yaw_rate + yaw_acceleration * physics_time_step, -2.5f, 2.5f);
            vehicle.heading = std::remainder(
                vehicle.heading + vehicle.yaw_rate * physics_time_step, 6.2831853072f);
            const float mid_heading =
                std::remainder(safe_heading + vehicle.yaw_rate * physics_time_step * 0.5f,
                               6.2831853072f);
            vehicle.x +=
                (vehicle.speed * std::cos(mid_heading) -
                 vehicle.lateral_speed * std::sin(mid_heading)) *
                physics_time_step;
            vehicle.y +=
                (vehicle.speed * std::sin(mid_heading) +
                 vehicle.lateral_speed * std::cos(mid_heading)) *
                physics_time_step;
            vehicle.longitudinal_acceleration = longitudinal_acceleration;
            vehicle.lateral_acceleration = lateral_force_acceleration;

            float normal_x = 0.0f;
            float normal_y = 0.0f;
            if (vehicle.x < vehicle_radius || vehicle.x > map_size - vehicle_radius)
                normal_x = vehicle.x < vehicle_radius ? 1.0f : -1.0f;
            if (vehicle.y < vehicle_radius || vehicle.y > map_size - vehicle_radius)
                normal_y = vehicle.y < vehicle_radius ? 1.0f : -1.0f;
            collided = normal_x != 0.0f || normal_y != 0.0f;
            for (const auto &obstacle : obstacles)
            {
                const float delta_x = vehicle.x - obstacle.x;
                const float delta_y = vehicle.y - obstacle.y;
                const float minimum_distance = obstacle.radius + vehicle_radius;
                const float distance = std::hypot(delta_x, delta_y);
                if (distance < minimum_distance)
                {
                    collided = true;
                    normal_x = distance > 1.0e-5f
                                   ? delta_x / distance
                                   : -std::cos(vehicle.heading);
                    normal_y = distance > 1.0e-5f
                                   ? delta_y / distance
                                   : -std::sin(vehicle.heading);
                    break;
                }
            }
            if (collided)
            {
                const float normal_length = std::hypot(normal_x, normal_y);
                if (normal_length > 0.0f)
                {
                    normal_x /= normal_length;
                    normal_y /= normal_length;
                }
                const float velocity_x =
                    vehicle.speed * std::cos(vehicle.heading) -
                    vehicle.lateral_speed * std::sin(vehicle.heading);
                const float velocity_y =
                    vehicle.speed * std::sin(vehicle.heading) +
                    vehicle.lateral_speed * std::cos(vehicle.heading);
                impact_speed =
                    std::abs(velocity_x * normal_x + velocity_y * normal_y);
                const float impulse = vehicle.mass_kg * impact_speed;
                collision_force_n = impulse / physics_time_step;
                cumulative_force_n += collision_force_n;
                cumulative_impulse_ns += impulse;
                ++collisions;
                vehicle.x = safe_x;
                vehicle.y = safe_y;
                vehicle.heading = safe_heading;
                vehicle.speed = 0.0f;
                vehicle.lateral_speed = 0.0f;
                vehicle.longitudinal_acceleration =
                    -speed_before_substep / physics_time_step;
                vehicle.lateral_acceleration = 0.0f;
                vehicle.yaw_rate = 0.0f;
                done = true;
                break;
            }
        }
        ++steps;
        if (!collided)
            vehicle.longitudinal_acceleration =
                (vehicle.speed - initial_speed) / time_step;

        float reward = (previous_distance - distance_to_goal()) * 1.5f - 0.02f -
                       0.005f * std::abs(steering);
        const float clearance = nearest_obstacle_distance();
        if (clearance < 4.0f)
            reward -= (4.0f - clearance) * 0.08f;

        if (collided)
        {
            reward -= 40.0f + std::min(impact_speed * 2.0f, 20.0f);
        }
        else
        {
            collision_force_n = 0.0f;
            const float goal_distance = distance_to_goal();
            if (goal_distance <= 3.0f)
            {
                success = true;
                done = true;
                reward += 100.0f;
            }
            else if (steps >= max_episode_steps)
            {
                done = true;
                reward -= 10.0f;
            }
        }
        return {reward, done, success, collision_force_n};
    }
};

struct DrivingPolicyImpl : torch::nn::Module
{
    DrivingPolicyImpl()
    {
        actor1 = register_module("actor1", torch::nn::Linear(state_size, 64));
        actor2 = register_module("actor2", torch::nn::Linear(64, 64));
        actor_output = register_module("actor_output", torch::nn::Linear(64, 3));
        critic1 = register_module("critic1", torch::nn::Linear(state_size, 64));
        critic2 = register_module("critic2", torch::nn::Linear(64, 64));
        critic_output = register_module("critic_output", torch::nn::Linear(64, 1));
        log_standard_deviation = register_parameter("log_standard_deviation", torch::zeros({3}));
    }

    std::pair<torch::Tensor, torch::Tensor> forward(torch::Tensor state)
    {
        auto actor = torch::tanh(actor1->forward(state));
        actor = torch::tanh(actor2->forward(actor));
        auto critic = torch::tanh(critic1->forward(state));
        critic = torch::tanh(critic2->forward(critic));
        return {actor_output->forward(actor), critic_output->forward(critic)};
    }

    torch::nn::Linear actor1{nullptr}, actor2{nullptr}, actor_output{nullptr};
    torch::nn::Linear critic1{nullptr}, critic2{nullptr}, critic_output{nullptr};
    torch::Tensor log_standard_deviation;
};
TORCH_MODULE(DrivingPolicy);

std::mutex policy_mutex;
DrivingPolicy loaded_policy{nullptr};
std::mutex world_mutex;
std::unique_ptr<World> active_world;

using LogCallback = void (*)(const char *, void *);

struct TrainingHistory
{
    uint64_t episodes = 0;
    uint64_t successes = 0;
};

TrainingHistory read_training_history(const std::filesystem::path &path)
{
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error("기존 주행 결과를 읽을 수 없습니다: " + path.string());

    std::string line;
    if (!std::getline(file, line) || line != metrics_header)
        throw std::runtime_error("기존 주행 결과 CSV 헤더가 현재 형식과 다릅니다.");

    TrainingHistory history;
    while (std::getline(file, line))
    {
        std::stringstream row(line);
        std::vector<std::string> fields;
        std::string field;
        while (std::getline(row, field, ','))
            fields.push_back(field);
        if (fields.size() != 12)
            throw std::runtime_error("기존 주행 결과 CSV에 잘못된 행이 있습니다.");

        size_t parsed = 0;
        const auto episode = std::stoull(fields[0], &parsed);
        if (parsed != fields[0].size() || episode != history.episodes + 1)
            throw std::runtime_error("기존 주행 결과의 에피소드 번호가 연속적이지 않습니다.");
        const int success = std::stoi(fields[7], &parsed);
        if (parsed != fields[7].size() || (success != 0 && success != 1))
            throw std::runtime_error("기존 주행 결과의 도착 여부가 올바르지 않습니다.");
        ++history.episodes;
        history.successes += success == 1 ? 1U : 0U;
    }
    return history;
}

void emit_log(LogCallback callback, void *user_data, const std::string &message)
{
    if (callback)
        callback(message.c_str(), user_data);
}

void set_error(char *buffer, size_t capacity, const std::string &message) noexcept
{
    if (!buffer || capacity == 0)
        return;
    const size_t length = std::min(capacity - 1, message.size());
    std::memcpy(buffer, message.data(), length);
    buffer[length] = '\0';
}

void validate_config(int episodes, int obstacle_count, float goal_x, float goal_y,
                     float mass_kg, float steering_degrees)
{
    if (episodes < 1 || episodes > 5000)
        throw std::invalid_argument("에피소드 수는 1~5000 범위여야 합니다.");
    if (obstacle_count < 0 || obstacle_count > static_cast<int>(max_obstacles))
        throw std::invalid_argument("장애물 수는 0~64 범위여야 합니다.");
    if (!std::isfinite(goal_x) || !std::isfinite(goal_y) ||
        goal_x < 10.0f || goal_x > 95.0f || goal_y < 10.0f || goal_y > 95.0f)
        throw std::invalid_argument("목적지 좌표는 맵 안쪽 10~95m 범위여야 합니다.");
    if (!std::isfinite(mass_kg) || mass_kg < 500.0f || mass_kg > 8000.0f)
        throw std::invalid_argument("차량 질량은 500~8000kg 범위여야 합니다.");
    if (!std::isfinite(steering_degrees) ||
        steering_degrees < 10.0f || steering_degrees > 45.0f)
        throw std::invalid_argument("최대 조향각은 10~45도 범위여야 합니다.");
}

float gaussian_log_probability(const torch::Tensor &action, const torch::Tensor &mean,
                               const torch::Tensor &log_std)
{
    const auto standard_deviation = torch::exp(log_std);
    const auto normalized = (action - mean) / standard_deviation;
    const auto log_probability =
        -0.5f * (normalized.pow(2) + 2.0f * log_std + std::log(6.2831853072f));
    return log_probability.sum(1).item<float>();
}

Action sample_action(DrivingPolicy &policy, const std::array<float, state_size> &observation)
{
    auto state = torch::tensor(
                     std::vector<float>(observation.begin(), observation.end()), torch::kFloat32)
                     .view({1, static_cast<int64_t>(state_size)});
    auto output = policy->forward(state);
    auto log_std = torch::clamp(policy->log_standard_deviation, -2.0f, 0.5f);
    auto raw = output.first + torch::exp(log_std) * torch::randn_like(output.first);
    auto normalized = torch::tanh(raw);
    return {
        normalized[0][0].item<float>(),
        (normalized[0][1].item<float>() + 1.0f) * 0.5f,
        normalized[0][2].item<float>(),
        {raw[0][0].item<float>(), raw[0][1].item<float>(), raw[0][2].item<float>()},
        gaussian_log_probability(raw, output.first, log_std),
        output.second.item<float>()};
}

Action infer_action(DrivingPolicy &policy, const std::array<float, state_size> &observation)
{
    auto state = torch::tensor(
                     std::vector<float>(observation.begin(), observation.end()), torch::kFloat32)
                     .view({1, static_cast<int64_t>(state_size)});
    auto output = policy->forward(state);
    const auto normalized = torch::tanh(output.first);
    return {
        normalized[0][0].item<float>(),
        (normalized[0][1].item<float>() + 1.0f) * 0.5f,
        normalized[0][2].item<float>(),
        {},
        0.0f,
        output.second.item<float>()};
}

struct Transition
{
    std::array<float, state_size> state;
    std::array<float, 3> action;
    float log_probability;
    float value;
    float reward;
};

void optimize_policy(DrivingPolicy &policy, torch::optim::Adam &optimizer,
                     const std::vector<Transition> &trajectory)
{
    const size_t count = trajectory.size();
    if (count < 2)
        return;

    std::vector<float> states(count * state_size);
    std::vector<float> actions(count * 3);
    std::vector<float> old_log_probabilities(count);
    std::vector<float> values(count);
    std::vector<float> rewards(count);
    for (size_t index = 0; index < count; ++index)
    {
        std::copy(trajectory[index].state.begin(), trajectory[index].state.end(),
                  states.begin() + index * state_size);
        std::copy(trajectory[index].action.begin(), trajectory[index].action.end(),
                  actions.begin() + index * 3);
        old_log_probabilities[index] = trajectory[index].log_probability;
        values[index] = trajectory[index].value;
        rewards[index] = trajectory[index].reward;
    }

    constexpr float gamma = 0.99f;
    constexpr float lambda = 0.95f;
    std::vector<float> returns(count);
    std::vector<float> advantages(count);
    float accumulated_advantage = 0.0f;
    for (size_t reverse_index = count; reverse_index > 0; --reverse_index)
    {
        const size_t index = reverse_index - 1;
        const float next_value = index + 1 < count ? values[index + 1] : 0.0f;
        const float delta = rewards[index] + gamma * next_value - values[index];
        accumulated_advantage = delta + gamma * lambda * accumulated_advantage;
        advantages[index] = accumulated_advantage;
        returns[index] = accumulated_advantage + values[index];
    }

    const auto options = torch::TensorOptions().dtype(torch::kFloat32);
    auto state_tensor = torch::from_blob(
                            states.data(),
                            {static_cast<int64_t>(count), static_cast<int64_t>(state_size)},
                            options)
                            .clone();
    auto action_tensor =
        torch::from_blob(actions.data(), {static_cast<int64_t>(count), 3}, options).clone();
    auto old_log_tensor = torch::from_blob(
                              old_log_probabilities.data(), {static_cast<int64_t>(count)}, options)
                              .clone();
    auto return_tensor =
        torch::from_blob(returns.data(), {static_cast<int64_t>(count)}, options).clone();
    auto advantage_tensor =
        torch::from_blob(advantages.data(), {static_cast<int64_t>(count)}, options).clone();
    advantage_tensor =
        (advantage_tensor - advantage_tensor.mean()) / (advantage_tensor.std(false) + 1.0e-8f);

    constexpr int epochs = 4;
    constexpr int batch_size = 64;
    for (int epoch = 0; epoch < epochs; ++epoch)
    {
        auto permutation = torch::randperm(static_cast<int64_t>(count), torch::kLong);
        for (int64_t start = 0; start < static_cast<int64_t>(count); start += batch_size)
        {
            const int64_t end = std::min<int64_t>(start + batch_size, count);
            auto indices = permutation.slice(0, start, end);
            auto batch_states = state_tensor.index_select(0, indices);
            auto batch_actions = action_tensor.index_select(0, indices);
            auto batch_old_log = old_log_tensor.index_select(0, indices);
            auto batch_returns = return_tensor.index_select(0, indices);
            auto batch_advantages = advantage_tensor.index_select(0, indices);

            auto output = policy->forward(batch_states);
            auto log_std = torch::clamp(policy->log_standard_deviation, -2.0f, 0.5f);
            auto standard_deviation = torch::exp(log_std);
            auto normalized = (batch_actions - output.first) / standard_deviation;
            auto log_probabilities =
                (-0.5f * (normalized.pow(2) + 2.0f * log_std +
                          std::log(6.2831853072f)))
                    .sum(1);
            auto ratio = torch::exp(log_probabilities - batch_old_log);
            auto unclipped = ratio * batch_advantages;
            auto clipped = torch::clamp(ratio, 0.8f, 1.2f) * batch_advantages;
            auto policy_loss = -torch::minimum(unclipped, clipped).mean();
            auto value_loss = torch::mse_loss(output.second.squeeze(1), batch_returns);
            auto entropy =
                (log_std + 0.5f * std::log(6.2831853072f * 2.7182818284f)).sum();
            auto loss = policy_loss + 0.5f * value_loss - 0.01f * entropy;

            optimizer.zero_grad();
            loss.backward();
            torch::nn::utils::clip_grad_norm_(policy->parameters(), 0.5);
            optimizer.step();
        }
    }
}

void copy_snapshot(const World &world, DrivingSnapshot &snapshot);

} // namespace

extern "C"
{
DRIVING_EXPORT int run_driving_training(
    const char *output_directory, int episodes, int obstacle_count, uint32_t training_seed,
    float goal_x, float goal_y, float mass_kg, float steering_degrees, int resume,
    int robust_scenarios,
    LogCallback callback, void *user_data, char *error_buffer, size_t error_capacity) noexcept
{
    try
    {
        if (!output_directory)
            throw std::invalid_argument("학습 결과 경로가 null입니다.");
        if (resume != 0 && resume != 1)
            throw std::invalid_argument("이어 학습 여부가 올바르지 않습니다.");
        if (robust_scenarios != 0 && robust_scenarios != 1)
            throw std::invalid_argument("맵 다양화 학습 여부가 올바르지 않습니다.");
        validate_config(episodes, obstacle_count, goal_x, goal_y, mass_kg, steering_degrees);
        const auto output_path = std::filesystem::u8path(output_directory);
        std::filesystem::create_directories(output_path);
        const auto metrics_path = output_path / "driving_metrics.csv";
        const auto model_path = output_path / "driving_policy_v2.pt";
        const auto optimizer_path = output_path / "driving_optimizer_v2.pt";
        TrainingHistory history;
        if (resume != 0)
        {
            if (!std::filesystem::is_regular_file(model_path))
                throw std::runtime_error("이어 학습할 주행 정책 모델이 없습니다.");
            history = read_training_history(metrics_path);
        }
        std::ofstream metrics(
            metrics_path, resume != 0 ? std::ios::app : std::ios::trunc);
        if (!metrics)
            throw std::runtime_error("주행 학습 결과 CSV를 열 수 없습니다.");
        if (resume == 0)
            metrics << metrics_header << '\n';

        DrivingPolicy policy;
        if (resume != 0)
        {
            torch::serialize::InputArchive archive;
            archive.load_from(model_path.string());
            policy->load(archive);
        }
        torch::optim::Adam optimizer(policy->parameters(), torch::optim::AdamOptions(0.0003));
        if (resume != 0 && std::filesystem::is_regular_file(optimizer_path))
        {
            torch::serialize::InputArchive archive;
            archive.load_from(optimizer_path.string());
            optimizer.load(archive);
        }
        else if (resume != 0)
        {
            emit_log(callback, user_data,
                     "기존 정책에는 Adam 상태가 없어 가중치를 이어받고 최적화 상태는 새로 시작합니다.");
        }
        auto save_training_state = [&]()
        {
            metrics.flush();
            if (!metrics)
                throw std::runtime_error("주행 학습 결과 CSV 쓰기에 실패했습니다.");
            torch::serialize::OutputArchive archive;
            policy->save(archive);
            archive.save_to(model_path.string());
            torch::serialize::OutputArchive optimizer_archive;
            optimizer.save(optimizer_archive);
            optimizer_archive.save_to(optimizer_path.string());
        };
        std::mt19937 random(training_seed + static_cast<uint32_t>(history.episodes));
        uint64_t successful_episodes = history.successes;
        const uint64_t total_episodes = history.episodes + static_cast<uint64_t>(episodes);
        std::ostringstream start_message;
        start_message << (resume != 0 ? "기존 정책 이어 학습: " : "PPO 주행 학습 시작: ")
                      << episodes << " 에피소드, "
                      << (robust_scenarios != 0 ? "맵 다양화, 최대 " : "")
                      << obstacle_count << "개 장애물, 목적지 (" << goal_x << ", " << goal_y
                      << ")m, 시드 " << training_seed;
        emit_log(callback, user_data, start_message.str());

        std::uniform_real_distribution<float> goal_position(10.0f, 95.0f);
        uint64_t batch_successes = 0;
        for (int episode = 1; episode <= episodes; ++episode)
        {
            if (is_training_cancel_requested(1))
            {
                save_training_state();
                emit_log(callback, user_data, "중지 요청을 받아 완료한 에피소드까지 저장했습니다.");
                return 2;
            }
            const uint32_t episode_seed = random();
            const uint64_t episode_number = history.episodes + static_cast<uint64_t>(episode);
            float episode_goal_x = goal_x;
            float episode_goal_y = goal_y;
            int episode_obstacle_count = obstacle_count;
            if (robust_scenarios != 0)
            {
                episode_goal_x = goal_position(random);
                episode_goal_y = goal_position(random);
                const float difficulty = static_cast<float>(episode) / episodes;
                const int current_max_obstacles =
                    static_cast<int>(std::ceil(obstacle_count * difficulty));
                std::uniform_int_distribution<int> obstacle_count_distribution(
                    0, current_max_obstacles);
                episode_obstacle_count = obstacle_count_distribution(random);
            }
            const float episode_mass = mass_kg;
            const float episode_steering = steering_degrees;
            World world(
                episode_seed, episode_obstacle_count, episode_goal_x, episode_goal_y,
                episode_mass, episode_steering);
            std::vector<Transition> trajectory;
            trajectory.reserve(max_episode_steps);
            {
                torch::NoGradGuard no_grad;
                for (int step = 0; step < max_episode_steps; ++step)
                {
                    if (is_training_cancel_requested(1))
                    {
                        save_training_state();
                        emit_log(callback, user_data,
                                 "중지 요청을 받아 현재 에피소드는 취소하고 완료한 에피소드까지 저장했습니다.");
                        return 2;
                    }
                    const auto state = world.observation();
                    const auto action = sample_action(policy, state);
                    const auto result = world.step(action.drive, action.brake, action.steering);
                    trajectory.push_back(
                        {state, action.raw, action.log_probability, action.value, result.reward});
                    if (result.done)
                        break;
                }
            }
            optimize_policy(policy, optimizer, trajectory);
            if (world.success)
            {
                ++successful_episodes;
                ++batch_successes;
            }
            metrics << episode_number << ',' << episode_seed << ',' << episode_obstacle_count
                    << ',' << episode_goal_x << ',' << episode_goal_y << ',' << episode_mass
                    << ',' << episode_steering << ','
                    << (world.success ? 1 : 0) << ',' << world.steps << ',' << world.collisions
                    << ',' << world.cumulative_force_n << ',' << world.cumulative_impulse_ns
                    << '\n';
            if (!metrics)
                throw std::runtime_error("주행 학습 결과 CSV 쓰기에 실패했습니다.");

            if (episode % 10 == 0 || episode == episodes)
            {
                std::ostringstream progress;
                progress << "Episode " << episode_number << "/" << total_episodes
                         << " | 도착 " << successful_episodes << "/" << episode_number
                         << " (" << std::fixed << std::setprecision(1)
                         << 100.0 * successful_episodes / episode_number << "%)";
                if (robust_scenarios != 0)
                {
                    progress << " | 이번 맵 다양화 학습 도착률 " << batch_successes << "/"
                             << episode << " (" << 100.0 * batch_successes / episode
                             << "%)";
                }
                emit_log(callback, user_data, progress.str());
            }
        }

        save_training_state();
        emit_log(callback, user_data, "주행 정책, 최적화 상태와 에피소드별 지표를 저장했습니다.");
        return 0;
    }
    catch (const std::exception &error)
    {
        set_error(error_buffer, error_capacity, error.what());
        return 1;
    }
    catch (...)
    {
        set_error(error_buffer, error_capacity, "알 수 없는 주행 학습 오류입니다.");
        return 1;
    }
}

DRIVING_EXPORT int load_driving_policy(
    const char *model_path, char *error_buffer, size_t error_capacity) noexcept
{
    try
    {
        if (!model_path)
            throw std::invalid_argument("주행 모델 경로가 null입니다.");
        auto policy = DrivingPolicy();
        torch::serialize::InputArchive archive;
        archive.load_from(std::filesystem::u8path(model_path).string());
        policy->load(archive);
        policy->eval();
        {
            std::lock_guard<std::mutex> lock(policy_mutex);
            loaded_policy = std::move(policy);
        }
        return 0;
    }
    catch (const std::exception &error)
    {
        set_error(error_buffer, error_capacity, error.what());
        return 1;
    }
    catch (...)
    {
        set_error(error_buffer, error_capacity, "알 수 없는 주행 모델 로드 오류입니다.");
        return 1;
    }
}

DRIVING_EXPORT int start_driving_simulation(
    uint32_t seed, int obstacle_count, float goal_x, float goal_y,
    float mass_kg, float steering_degrees, DrivingSnapshot *snapshot,
    char *error_buffer, size_t error_capacity) noexcept
{
    try
    {
        if (!snapshot)
            throw std::invalid_argument("주행 시뮬레이션 결과 버퍼가 null입니다.");
        validate_config(1, obstacle_count, goal_x, goal_y, mass_kg, steering_degrees);
        {
            std::lock_guard<std::mutex> lock(policy_mutex);
            if (!loaded_policy)
                throw std::runtime_error("먼저 주행 정책 모델을 학습하고 불러와야 합니다.");
        }
        auto world =
            std::make_unique<World>(seed, obstacle_count, goal_x, goal_y, mass_kg, steering_degrees);
        std::lock_guard<std::mutex> lock(world_mutex);
        active_world = std::move(world);
        copy_snapshot(*active_world, *snapshot);
        return 0;
    }
    catch (const std::exception &error)
    {
        set_error(error_buffer, error_capacity, error.what());
        return 1;
    }
    catch (...)
    {
        set_error(error_buffer, error_capacity, "알 수 없는 시뮬레이션 초기화 오류입니다.");
        return 1;
    }
}

DRIVING_EXPORT int step_driving_simulation(
    DrivingSnapshot *snapshot, char *error_buffer, size_t error_capacity) noexcept
{
    try
    {
        if (!snapshot)
            throw std::invalid_argument("주행 시뮬레이션 결과 버퍼가 null입니다.");
        std::lock_guard<std::mutex> world_lock(world_mutex);
        if (!active_world)
            throw std::runtime_error("주행 시뮬레이션이 시작되지 않았습니다.");
        std::lock_guard<std::mutex> policy_lock(policy_mutex);
        if (!loaded_policy)
            throw std::runtime_error("주행 정책 모델이 로드되지 않았습니다.");

        torch::NoGradGuard no_grad;
        const auto action = infer_action(loaded_policy, active_world->observation());
        active_world->step(action.drive, action.brake, action.steering);
        copy_snapshot(*active_world, *snapshot);
        return 0;
    }
    catch (const std::exception &error)
    {
        set_error(error_buffer, error_capacity, error.what());
        return 1;
    }
    catch (...)
    {
        set_error(error_buffer, error_capacity, "알 수 없는 주행 시뮬레이션 오류입니다.");
        return 1;
    }
}

DRIVING_EXPORT int set_driving_simulation_goal(
    float goal_x, float goal_y, DrivingSnapshot *snapshot,
    char *error_buffer, size_t error_capacity) noexcept
{
    try
    {
        if (!snapshot)
            throw std::invalid_argument("주행 시뮬레이션 결과 버퍼가 null입니다.");
        if (!std::isfinite(goal_x) || !std::isfinite(goal_y) ||
            goal_x < 0.0f || goal_x > map_size || goal_y < 0.0f || goal_y > map_size)
            throw std::invalid_argument("목적지 좌표는 맵 안쪽 0~100m 범위여야 합니다.");
        std::lock_guard<std::mutex> lock(world_mutex);
        if (!active_world)
            throw std::runtime_error("주행 시뮬레이션이 시작되지 않았습니다.");

        active_world->goal_x = goal_x;
        active_world->goal_y = goal_y;
        if (active_world->done)
        {
            active_world->done = false;
            active_world->success = false;
            active_world->steps = 0;
        }
        if (active_world->distance_to_goal() <= 3.0f)
        {
            active_world->done = true;
            active_world->success = true;
        }
        copy_snapshot(*active_world, *snapshot);
        return 0;
    }
    catch (const std::exception &error)
    {
        set_error(error_buffer, error_capacity, error.what());
        return 1;
    }
    catch (...)
    {
        set_error(error_buffer, error_capacity, "알 수 없는 목적지 변경 오류입니다.");
        return 1;
    }
}
}

namespace
{
void copy_snapshot(const World &world, DrivingSnapshot &snapshot)
{
    snapshot = {};
    snapshot.x = world.vehicle.x;
    snapshot.y = world.vehicle.y;
    snapshot.heading_rad = world.vehicle.heading;
    snapshot.speed_mps = world.speed_magnitude();
    snapshot.longitudinal_acceleration_mps2 = world.vehicle.longitudinal_acceleration;
    snapshot.lateral_acceleration_mps2 = world.vehicle.lateral_acceleration;
    snapshot.yaw_rate_rad_s = world.vehicle.yaw_rate;
    snapshot.goal_x = world.goal_x;
    snapshot.goal_y = world.goal_y;
    snapshot.throttle = world.throttle;
    snapshot.reverse = world.reverse;
    snapshot.brake = world.brake;
    snapshot.steering = world.steering;
    snapshot.collision_force_n = world.collision_force_n;
    snapshot.cumulative_force_n = world.cumulative_force_n;
    snapshot.cumulative_impulse_ns = world.cumulative_impulse_ns;
    snapshot.obstacle_count = static_cast<uint32_t>(world.obstacles.size());
    snapshot.steps = world.steps;
    snapshot.collisions = world.collisions;
    snapshot.done = world.done ? 1U : 0U;
    snapshot.success = world.success ? 1U : 0U;
    for (size_t index = 0; index < world.obstacles.size(); ++index)
    {
        snapshot.obstacle_x[index] = world.obstacles[index].x;
        snapshot.obstacle_y[index] = world.obstacles[index].y;
        snapshot.obstacle_radius[index] = world.obstacles[index].radius;
    }
}
}
