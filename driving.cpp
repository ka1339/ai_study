#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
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
struct VehiclePhysics
{
    float mass_kg;
    float max_steering_degrees;
    float vehicle_radius_m;
    float front_axle_distance_m;
    float rear_axle_distance_m;
    float steering_time_constant_s;
    float tire_friction_coefficient;
    float front_cornering_stiffness_n_rad;
    float rear_cornering_stiffness_n_rad;
    float rolling_resistance_coeff;
    float aero_drag_coeff;
    float max_drive_force_n;
    float max_reverse_force_n;
    float max_brake_force_n;
    float max_forward_speed_mps;
    float max_reverse_speed_mps;
};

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
constexpr float goal_radius_m = 3.0f;
constexpr float goal_stop_speed_mps = 0.05f;
constexpr char metrics_header[] =
    "episode,seed,obstacle_count,goal_x_m,goal_y_m,mass_kg,steering_degrees,"
    "success,steps,collisions,cumulative_force_n,cumulative_impulse_ns,stage,expert_success,"
    "reverse_demo_success,reverse_steps";
constexpr int fixed_task_stage = 0;
constexpr int nearby_maps_stage = 1;
constexpr int diverse_maps_stage = 2;
constexpr int completed_training_stage = 3;
constexpr uint64_t stage_evaluation_interval = 100;
constexpr uint64_t checkpoint_evaluation_interval = 24;
constexpr uint64_t curriculum_window_size = 50;
constexpr size_t ppo_rollout_episodes = 8;
constexpr size_t stage_validation_scenarios = 200;
constexpr size_t checkpoint_validation_scenarios = 32;
constexpr size_t reverse_validation_scenarios = 50;
constexpr size_t checkpoint_reverse_scenarios = 32;

struct Obstacle
{
    float x;
    float y;
    float radius;
    float vx = 0.0f;
    float vy = 0.0f;
};

struct Vehicle
{
    float mass_kg;
    float max_steering_degrees;
    VehiclePhysics physics;
    float x = 8.0f;
    float y = 8.0f;
    float heading = 0.0f;
    float speed = 0.0f;
    float lateral_speed = 0.0f;
    float steering_angle = 0.0f;
    float longitudinal_acceleration = 0.0f;
    float lateral_acceleration = 0.0f;
    float yaw_rate = 0.0f;

    float wheelbase() const
    {
        return physics.front_axle_distance_m + physics.rear_axle_distance_m;
    }
};

constexpr char physics_config_filename[] = "vehicle_physics.cfg";

VehiclePhysics default_vehicle_physics()
{
    return {
        1500.0f,
        35.0f,
        vehicle_radius,
        front_axle_distance,
        rear_axle_distance,
        steering_time_constant,
        tire_friction_coefficient,
        front_cornering_stiffness_n_rad,
        rear_cornering_stiffness_n_rad,
        0.015f,
        0.42f,
        6000.0f,
        3500.0f,
        12000.0f,
        30.0f,
        8.0f};
}

VehiclePhysics physics_from_legacy(float mass_kg, float steering_degrees)
{
    auto physics = default_vehicle_physics();
    physics.mass_kg = mass_kg;
    physics.max_steering_degrees = steering_degrees;
    return physics;
}

bool physics_matches(const VehiclePhysics &a, const VehiclePhysics &b)
{
    const auto close = [](float lhs, float rhs) { return std::abs(lhs - rhs) <= 1.0e-4f * std::max(1.0f, std::abs(rhs)); };
    return close(a.mass_kg, b.mass_kg) &&
           close(a.max_steering_degrees, b.max_steering_degrees) &&
           close(a.vehicle_radius_m, b.vehicle_radius_m) &&
           close(a.front_axle_distance_m, b.front_axle_distance_m) &&
           close(a.rear_axle_distance_m, b.rear_axle_distance_m) &&
           close(a.steering_time_constant_s, b.steering_time_constant_s) &&
           close(a.tire_friction_coefficient, b.tire_friction_coefficient) &&
           close(a.front_cornering_stiffness_n_rad, b.front_cornering_stiffness_n_rad) &&
           close(a.rear_cornering_stiffness_n_rad, b.rear_cornering_stiffness_n_rad) &&
           close(a.rolling_resistance_coeff, b.rolling_resistance_coeff) &&
           close(a.aero_drag_coeff, b.aero_drag_coeff) &&
           close(a.max_drive_force_n, b.max_drive_force_n) &&
           close(a.max_reverse_force_n, b.max_reverse_force_n) &&
           close(a.max_brake_force_n, b.max_brake_force_n) &&
           close(a.max_forward_speed_mps, b.max_forward_speed_mps) &&
           close(a.max_reverse_speed_mps, b.max_reverse_speed_mps);
}

void write_vehicle_physics_file(const std::filesystem::path &path, const VehiclePhysics &p)
{
    std::ofstream file(path, std::ios::trunc);
    if (!file)
        throw std::runtime_error("차량 물성 설정 파일을 쓸 수 없습니다: " + path.string());
    file << std::setprecision(9)
         << "mass_kg=" << p.mass_kg << '\n'
         << "max_steering_degrees=" << p.max_steering_degrees << '\n'
         << "vehicle_radius_m=" << p.vehicle_radius_m << '\n'
         << "front_axle_distance_m=" << p.front_axle_distance_m << '\n'
         << "rear_axle_distance_m=" << p.rear_axle_distance_m << '\n'
         << "steering_time_constant_s=" << p.steering_time_constant_s << '\n'
         << "tire_friction_coefficient=" << p.tire_friction_coefficient << '\n'
         << "front_cornering_stiffness_n_rad=" << p.front_cornering_stiffness_n_rad << '\n'
         << "rear_cornering_stiffness_n_rad=" << p.rear_cornering_stiffness_n_rad << '\n'
         << "rolling_resistance_coeff=" << p.rolling_resistance_coeff << '\n'
         << "aero_drag_coeff=" << p.aero_drag_coeff << '\n'
         << "max_drive_force_n=" << p.max_drive_force_n << '\n'
         << "max_reverse_force_n=" << p.max_reverse_force_n << '\n'
         << "max_brake_force_n=" << p.max_brake_force_n << '\n'
         << "max_forward_speed_mps=" << p.max_forward_speed_mps << '\n'
         << "max_reverse_speed_mps=" << p.max_reverse_speed_mps << '\n';
    if (!file)
        throw std::runtime_error("차량 물성 설정 파일 쓰기에 실패했습니다.");
}

VehiclePhysics read_vehicle_physics_file(const std::filesystem::path &path)
{
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error("차량 물성 설정 파일을 열 수 없습니다: " + path.string());
    auto p = default_vehicle_physics();
    std::string line;
    while (std::getline(file, line))
    {
        const auto pos = line.find('=');
        if (pos == std::string::npos)
            continue;
        const auto key = line.substr(0, pos);
        const float value = std::stof(line.substr(pos + 1));
        if (key == "mass_kg") p.mass_kg = value;
        else if (key == "max_steering_degrees") p.max_steering_degrees = value;
        else if (key == "vehicle_radius_m") p.vehicle_radius_m = value;
        else if (key == "front_axle_distance_m") p.front_axle_distance_m = value;
        else if (key == "rear_axle_distance_m") p.rear_axle_distance_m = value;
        else if (key == "steering_time_constant_s") p.steering_time_constant_s = value;
        else if (key == "tire_friction_coefficient") p.tire_friction_coefficient = value;
        else if (key == "front_cornering_stiffness_n_rad") p.front_cornering_stiffness_n_rad = value;
        else if (key == "rear_cornering_stiffness_n_rad") p.rear_cornering_stiffness_n_rad = value;
        else if (key == "rolling_resistance_coeff") p.rolling_resistance_coeff = value;
        else if (key == "aero_drag_coeff") p.aero_drag_coeff = value;
        else if (key == "max_drive_force_n") p.max_drive_force_n = value;
        else if (key == "max_reverse_force_n") p.max_reverse_force_n = value;
        else if (key == "max_brake_force_n") p.max_brake_force_n = value;
        else if (key == "max_forward_speed_mps") p.max_forward_speed_mps = value;
        else if (key == "max_reverse_speed_mps") p.max_reverse_speed_mps = value;
    }
    return p;
}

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

struct Waypoint
{
    float x;
    float y;
};

struct World;
Action apply_collision_safety_shield(const World &world, Action action);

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
    std::vector<Waypoint> navigation_path;
    size_t navigation_cursor = 0;
    bool interactive_simulation = false;
    bool collision_recovery_active = false;
    float collision_recovery_drive = -1.0f;
    uint32_t collision_recovery_steps = 0;
    uint32_t no_progress_steps = 0;
    bool expert_reverse_active = false;
    float expert_reverse_turn_sign = 1.0f;
    uint32_t expert_reverse_maneuver_steps = 0;
    uint32_t expert_reverse_steps = 0;
    bool done = false;
    bool success = false;

    World(uint32_t seed, int obstacle_count, float goal_x_value, float goal_y_value,
          const VehiclePhysics &physics, bool interactive = false)
        : vehicle{physics.mass_kg, physics.max_steering_degrees, physics},
          goal_x(goal_x_value), goal_y(goal_y_value),
          interactive_simulation(interactive)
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
                    float vx = 0.0f;
                    float vy = 0.0f;
                    if (index % 3 == 0)
                    {
                        std::uniform_real_distribution<float> speed_dist(0.8f, 1.8f);
                        std::uniform_real_distribution<float> angle_dist(0.0f, 6.2831853f);
                        const float speed = speed_dist(random);
                        const float angle = angle_dist(random);
                        vx = speed * std::cos(angle);
                        vy = speed * std::sin(angle);
                    }
                    obstacles.push_back({x, y, candidate_radius, vx, vy});
                    break;
                }
            }
            if (obstacles.size() != static_cast<size_t>(index + 1))
                throw std::runtime_error("장애물을 배치하지 못했습니다. 장애물 수를 줄여주세요.");
        }
        if (distance_to_goal() <= goal_radius_m &&
            speed_magnitude() <= goal_stop_speed_mps)
        {
            done = true;
            success = true;
        }
    }

    World(uint32_t seed, int obstacle_count, float goal_x_value, float goal_y_value,
          float mass_kg, float steering_degrees, bool interactive = false)
        : World(seed, obstacle_count, goal_x_value, goal_y_value,
                physics_from_legacy(mass_kg, steering_degrees), interactive)
    {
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
        const float r = vehicle.physics.vehicle_radius_m;
        float nearest = max_sensor_distance;
        for (const auto &obstacle : obstacles)
        {
            nearest = std::min(
                nearest,
                std::max(0.0f, std::hypot(obstacle.x - vehicle.x, obstacle.y - vehicle.y) -
                                   obstacle.radius - r));
        }
        return nearest;
    }

    float ray_distance(float relative_angle) const
    {
        const float r = vehicle.physics.vehicle_radius_m;
        const float angle = vehicle.heading + relative_angle;
        const float dx = std::cos(angle);
        const float dy = std::sin(angle);
        float nearest = max_sensor_distance;

        const float wall_x =
            dx > 0.0f ? (map_size - r - vehicle.x) / dx
                      : (dx < 0.0f ? (vehicle.x - r) / -dx
                                   : max_sensor_distance);
        const float wall_y =
            dy > 0.0f ? (map_size - r - vehicle.y) / dy
                      : (dy < 0.0f ? (vehicle.y - r) / -dy
                                   : max_sensor_distance);
        nearest = std::min(nearest, std::max(0.0f, std::min(wall_x, wall_y)));

        for (const auto &obstacle : obstacles)
        {
            const float offset_x = obstacle.x - vehicle.x;
            const float offset_y = obstacle.y - vehicle.y;
            const float projected = offset_x * dx + offset_y * dy;
            const float perpendicular_squared =
                offset_x * offset_x + offset_y * offset_y - projected * projected;
            const float radius = obstacle.radius + r;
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

        const auto safe_action = apply_collision_safety_shield(
            *this, {drive_value, brake_value, steering_value, {}, 0.0f, 0.0f});
        const float drive = std::clamp(safe_action.drive, -1.0f, 1.0f);
        const float start_x = vehicle.x;
        const float start_y = vehicle.y;
        throttle = std::max(drive, 0.0f);
        reverse = std::max(-drive, 0.0f);
        brake = std::clamp(safe_action.brake, 0.0f, 1.0f);
        steering = std::clamp(safe_action.steering, -1.0f, 1.0f);
        const float previous_distance = distance_to_goal();
        bool collided = false;
        float impact_speed = 0.0f;
        float initial_speed = vehicle.speed;
        const auto &p = vehicle.physics;
        const float wb = vehicle.wheelbase();
        const float target_steering_angle =
            steering * vehicle.max_steering_degrees * 0.0174532925f;
        const float front_normal_load =
            vehicle.mass_kg * 9.81f * p.rear_axle_distance_m / wb;
        const float rear_normal_load =
            vehicle.mass_kg * 9.81f * p.front_axle_distance_m / wb;
        const float yaw_inertia =
            vehicle.mass_kg * (p.front_axle_distance_m * p.front_axle_distance_m +
                               p.rear_axle_distance_m * p.rear_axle_distance_m) *
            0.5f;

        for (int substep = 0; substep < physics_substeps; ++substep)
        {
            for (auto &obstacle : obstacles)
            {
                if (obstacle.vx == 0.0f && obstacle.vy == 0.0f)
                    continue;
                obstacle.x += obstacle.vx * physics_time_step;
                obstacle.y += obstacle.vy * physics_time_step;
                const float margin = obstacle.radius + 2.0f;
                if (obstacle.x < margin)
                {
                    obstacle.x = margin;
                    obstacle.vx = std::abs(obstacle.vx);
                }
                else if (obstacle.x > map_size - margin)
                {
                    obstacle.x = map_size - margin;
                    obstacle.vx = -std::abs(obstacle.vx);
                }
                if (obstacle.y < margin)
                {
                    obstacle.y = margin;
                    obstacle.vy = std::abs(obstacle.vy);
                }
                else if (obstacle.y > map_size - margin)
                {
                    obstacle.y = map_size - margin;
                    obstacle.vy = -std::abs(obstacle.vy);
                }
                const float goal_dx = obstacle.x - goal_x;
                const float goal_dy = obstacle.y - goal_y;
                const float goal_dist = std::hypot(goal_dx, goal_dy);
                const float min_goal_dist = obstacle.radius + goal_radius_m + 2.0f;
                if (goal_dist < min_goal_dist && goal_dist > 1.0e-5f)
                {
                    const float nx = goal_dx / goal_dist;
                    const float ny = goal_dy / goal_dist;
                    obstacle.x = goal_x + nx * min_goal_dist;
                    obstacle.y = goal_y + ny * min_goal_dist;
                    const float dot = obstacle.vx * nx + obstacle.vy * ny;
                    if (dot < 0.0f)
                    {
                        obstacle.vx -= 2.0f * dot * nx;
                        obstacle.vy -= 2.0f * dot * ny;
                    }
                }
            }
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
                physics_time_step / p.steering_time_constant_s;

            const float tire_response =
                std::clamp(std::hypot(vehicle.speed, vehicle.lateral_speed), 0.0f, 1.0f);
            const float front_slip_angle =
                std::remainder(
                    vehicle.steering_angle -
                        std::atan2(vehicle.lateral_speed +
                                       p.front_axle_distance_m * vehicle.yaw_rate,
                                   vehicle.speed),
                    3.1415926536f);
            const float rear_slip_angle =
                std::remainder(
                    -std::atan2(vehicle.lateral_speed -
                                    p.rear_axle_distance_m * vehicle.yaw_rate,
                                vehicle.speed),
                    3.1415926536f);
            const float max_front_tire_force =
                p.tire_friction_coefficient * front_normal_load;
            const float max_rear_tire_force =
                p.tire_friction_coefficient * rear_normal_load;
            const float front_tire_force = std::clamp(
                travel_direction * p.front_cornering_stiffness_n_rad * tire_response *
                    front_slip_angle,
                -max_front_tire_force, max_front_tire_force);
            const float rear_tire_force = std::clamp(
                travel_direction * p.rear_cornering_stiffness_n_rad * tire_response *
                    rear_slip_angle,
                -max_rear_tire_force, max_rear_tire_force);
            const float lateral_tire_force =
                front_tire_force * std::cos(vehicle.steering_angle) + rear_tire_force;
            const float total_tire_grip =
                p.tire_friction_coefficient * vehicle.mass_kg * 9.81f;
            const float available_longitudinal_force = std::sqrt(std::max(
                0.0f, total_tire_grip * total_tire_grip -
                          lateral_tire_force * lateral_tire_force));

            const float rolling_resistance =
                std::abs(vehicle.speed) > 0.05f
                    ? p.rolling_resistance_coeff * vehicle.mass_kg * 9.81f *
                          std::copysign(1.0f, vehicle.speed)
                    : 0.0f;
            const float aerodynamic_drag =
                p.aero_drag_coeff * vehicle.speed * std::abs(vehicle.speed);
            const float drive_force =
                std::min(p.max_drive_force_n * throttle + p.max_reverse_force_n * reverse,
                         available_longitudinal_force);
            const float brake_force =
                travel_direction *
                std::min(p.max_brake_force_n * brake, available_longitudinal_force);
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
                (p.front_axle_distance_m * front_tire_force *
                     std::cos(vehicle.steering_angle) -
                 p.rear_axle_distance_m * rear_tire_force) /
                yaw_inertia;

            const float drive_magnitude =
                std::min(p.max_drive_force_n * throttle + p.max_reverse_force_n * reverse,
                         available_longitudinal_force);
            const float brake_capacity =
                std::min(p.max_brake_force_n * brake, available_longitudinal_force);
            const float prev_speed = vehicle.speed;
            vehicle.speed = std::clamp(
                vehicle.speed + longitudinal_acceleration * physics_time_step,
                -p.max_reverse_speed_mps, p.max_forward_speed_mps);
            if (brake > 0.0f && brake_capacity >= drive_magnitude &&
                ((prev_speed > 0.0f && vehicle.speed <= 0.0f) ||
                 (prev_speed < 0.0f && vehicle.speed >= 0.0f) ||
                 std::abs(prev_speed) < 0.05f))
            {
                vehicle.speed = 0.0f;
                vehicle.lateral_speed = 0.0f;
                vehicle.yaw_rate = 0.0f;
            }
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
            const float r = vehicle.physics.vehicle_radius_m;
            if (vehicle.x < r || vehicle.x > map_size - r)
                normal_x = vehicle.x < r ? 1.0f : -1.0f;
            if (vehicle.y < r || vehicle.y > map_size - r)
                normal_y = vehicle.y < r ? 1.0f : -1.0f;
            collided = normal_x != 0.0f || normal_y != 0.0f;
            for (const auto &obstacle : obstacles)
            {
                const float delta_x = vehicle.x - obstacle.x;
                const float delta_y = vehicle.y - obstacle.y;
                const float minimum_distance = obstacle.radius + r;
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
                if (interactive_simulation)
                {
                    const float forward_clearance = ray_distance(0.0f);
                    const float reverse_clearance = ray_distance(3.1415927f);
                    if (std::max(forward_clearance, reverse_clearance) > 3.0f)
                    {
                        collision_recovery_active = true;
                        collision_recovery_drive =
                            reverse_clearance >= forward_clearance ? -1.0f : 1.0f;
                        collision_recovery_steps = 0;
                    }
                    else
                    {
                        done = true;
                    }
                }
                else
                {
                    done = true;
                }
                break;
            }
        }
        ++steps;
        const float displacement = std::hypot(vehicle.x - start_x, vehicle.y - start_y);
        if (collided)
            no_progress_steps = 0;
        else if (displacement < 0.05f && std::abs(vehicle.speed) < 0.3f)
            ++no_progress_steps;
        else
            no_progress_steps = 0;
        if (!collided)
            vehicle.longitudinal_acceleration =
                (vehicle.speed - initial_speed) / time_step;

        float reward = (previous_distance - distance_to_goal()) * 1.5f - 0.02f -
                       0.005f * std::abs(steering);
        const float clearance = nearest_obstacle_distance();
        if (clearance < 4.0f)
            reward -= 0.25f * std::pow(4.0f - clearance, 2.0f);

        if (collided)
        {
            reward -= 40.0f + std::min(impact_speed * 2.0f, 20.0f);
        }
        else
        {
            collision_force_n = 0.0f;
            const float goal_distance = distance_to_goal();
            const float speed = speed_magnitude();
            if (goal_distance < 15.0f)
            {
                const float desired_approach_speed = std::min(
                    7.0f, std::sqrt(2.0f * 1.5f * std::max(goal_distance - 1.5f, 0.0f)));
                if (speed > desired_approach_speed)
                    reward -= 0.15f * std::pow(speed - desired_approach_speed, 2.0f);
            }
            if (goal_distance <= goal_radius_m)
            {
                if (speed <= goal_stop_speed_mps)
                {
                    success = true;
                    done = true;
                    vehicle.speed = 0.0f;
                    vehicle.lateral_speed = 0.0f;
                    vehicle.yaw_rate = 0.0f;
                    reward += 100.0f;
                }
                else
                {
                    reward -= 0.5f * speed;
                    reward += 0.2f * brake;
                }
            }
            if (!done && steps >= max_episode_steps)
            {
                done = true;
                reward -= 10.0f;
            }
        }
        return {reward, done, success, collision_force_n};
    }
};

std::vector<Waypoint> plan_navigation_path(const World &world)
{
    constexpr int grid_size = 100;
    constexpr int cell_count = grid_size * grid_size;
    constexpr float obstacle_margin = 2.0f;
    constexpr float wall_margin = 1.0f;
    const float r = world.vehicle.physics.vehicle_radius_m;
    const auto is_blocked = [&](float x, float y)
    {
        if (x < r + wall_margin || y < r + wall_margin ||
            x > map_size - r - wall_margin ||
            y > map_size - r - wall_margin)
            return true;
        for (const auto &obstacle : world.obstacles)
        {
            const float clearance =
                obstacle.radius + r + obstacle_margin;
            if (std::hypot(x - obstacle.x, y - obstacle.y) < clearance)
                return true;
        }
        return false;
    };
    const auto cell_index = [](int x, int y) { return y * grid_size + x; };
    const int start_x = std::clamp(static_cast<int>(world.vehicle.x), 0, grid_size - 1);
    const int start_y = std::clamp(static_cast<int>(world.vehicle.y), 0, grid_size - 1);
    const int goal_x = std::clamp(static_cast<int>(world.goal_x), 0, grid_size - 1);
    const int goal_y = std::clamp(static_cast<int>(world.goal_y), 0, grid_size - 1);
    const int start = cell_index(start_x, start_y);
    const int goal = cell_index(goal_x, goal_y);
    std::vector<uint8_t> blocked(cell_count, 0);
    for (int y = 0; y < grid_size; ++y)
    {
        for (int x = 0; x < grid_size; ++x)
            blocked[cell_index(x, y)] = is_blocked(x + 0.5f, y + 0.5f) ? 1U : 0U;
    }
    blocked[start] = 0;
    blocked[goal] = 0;

    struct QueueEntry
    {
        float score;
        int index;
        bool operator>(const QueueEntry &other) const { return score > other.score; }
    };
    std::priority_queue<QueueEntry, std::vector<QueueEntry>, std::greater<QueueEntry>> frontier;
    std::vector<float> costs(cell_count, std::numeric_limits<float>::infinity());
    std::vector<int> parents(cell_count, -1);
    std::vector<uint8_t> visited(cell_count, 0);
    constexpr std::array<std::array<int, 2>, 8> directions{{
        {{-1, -1}}, {{0, -1}}, {{1, -1}}, {{-1, 0}},
        {{1, 0}}, {{-1, 1}}, {{0, 1}}, {{1, 1}}}};
    costs[start] = 0.0f;
    frontier.push({std::hypot(
                       static_cast<float>(goal_x - start_x),
                       static_cast<float>(goal_y - start_y)),
                   start});
    while (!frontier.empty())
    {
        const int current = frontier.top().index;
        frontier.pop();
        if (visited[current] != 0)
            continue;
        visited[current] = 1;
        if (current == goal)
            break;
        const int x = current % grid_size;
        const int y = current / grid_size;
        for (const auto &direction : directions)
        {
            const int next_x = x + direction[0];
            const int next_y = y + direction[1];
            if (next_x < 0 || next_x >= grid_size ||
                next_y < 0 || next_y >= grid_size)
                continue;
            const int next = cell_index(next_x, next_y);
            if (blocked[next] != 0 || visited[next] != 0)
                continue;
            if (direction[0] != 0 && direction[1] != 0 &&
                (blocked[cell_index(x + direction[0], y)] != 0 ||
                 blocked[cell_index(x, y + direction[1])] != 0))
                continue;
            const float step_cost =
                direction[0] != 0 && direction[1] != 0 ? 1.41421356f : 1.0f;
            const float candidate_cost = costs[current] + step_cost;
            if (candidate_cost >= costs[next])
                continue;
            costs[next] = candidate_cost;
            parents[next] = current;
            const float heuristic =
                std::hypot(static_cast<float>(goal_x - next_x),
                           static_cast<float>(goal_y - next_y));
            frontier.push({candidate_cost + heuristic, next});
        }
    }
    if (start != goal && parents[goal] == -1)
        return {};

    std::vector<Waypoint> raw_path;
    for (int current = goal; current != -1; current = parents[current])
    {
        raw_path.push_back(
            {static_cast<float>(current % grid_size) + 0.5f,
             static_cast<float>(current / grid_size) + 0.5f});
        if (current == start)
            break;
    }
    if (raw_path.empty() || (start != goal && parents[goal] == -1))
        return {};
    std::reverse(raw_path.begin(), raw_path.end());
    raw_path.front() = {world.vehicle.x, world.vehicle.y};
    raw_path.back() = {world.goal_x, world.goal_y};

    const auto line_is_clear = [&](const Waypoint &from, const Waypoint &to)
    {
        const float length = std::hypot(to.x - from.x, to.y - from.y);
        const int samples = std::max(1, static_cast<int>(std::ceil(length / 0.5f)));
        for (int sample = 1; sample < samples; ++sample)
        {
            const float fraction = static_cast<float>(sample) / samples;
            if (is_blocked(
                    from.x + (to.x - from.x) * fraction,
                    from.y + (to.y - from.y) * fraction))
                return false;
        }
        return true;
    };
    std::vector<Waypoint> path{raw_path.front()};
    size_t current = 0;
    while (current + 1 < raw_path.size())
    {
        size_t next = raw_path.size() - 1;
        while (next > current + 1 && !line_is_clear(raw_path[current], raw_path[next]))
            --next;
        path.push_back(raw_path[next]);
        current = next;
    }
    return path;
}

float inverse_tanh_action(float action)
{
    const float bounded = std::clamp(action, -0.98f, 0.98f);
    return 0.5f * std::log((1.0f + bounded) / (1.0f - bounded));
}

Action navigation_expert_action(World &world)
{
    if (world.collision_recovery_active)
    {
        const float recovery_clearance =
            world.ray_distance(world.collision_recovery_drive < 0.0f ? 3.1415927f : 0.0f);
        if (world.collision_recovery_steps < 18 && recovery_clearance > 1.5f)
        {
            ++world.collision_recovery_steps;
            const float drive = world.collision_recovery_drive * 0.5f;
            return apply_collision_safety_shield(world, {
                drive,
                0.0f,
                0.0f,
                {inverse_tanh_action(drive), inverse_tanh_action(-1.0f),
                 inverse_tanh_action(0.0f)},
                0.0f,
                0.0f});
        }
        world.collision_recovery_active = false;
        world.navigation_path = plan_navigation_path(world);
        world.navigation_cursor = 0;
    }

    if (world.no_progress_steps >= 20 && std::abs(world.vehicle.speed) < 0.8f)
    {
        const float forward_clearance = world.ray_distance(0.0f);
        const float reverse_clearance = world.ray_distance(3.1415927f);
        if (std::max(forward_clearance, reverse_clearance) > 3.0f)
        {
            world.collision_recovery_active = true;
            world.collision_recovery_drive =
                reverse_clearance >= forward_clearance ? -1.0f : 1.0f;
            world.collision_recovery_steps = 1;
            world.no_progress_steps = 0;
            const float drive = world.collision_recovery_drive * 0.5f;
            return apply_collision_safety_shield(world, {
                drive,
                0.0f,
                0.0f,
                {inverse_tanh_action(drive), inverse_tanh_action(-1.0f),
                 inverse_tanh_action(0.0f)},
                0.0f,
                0.0f});
        }
    }

    constexpr float lookahead_distance = 6.0f;
    const auto &path = world.navigation_path;
    Waypoint target{world.goal_x, world.goal_y};
    if (!path.empty())
    {
        while (world.navigation_cursor + 1 < path.size() &&
               std::hypot(
                   path[world.navigation_cursor].x - world.vehicle.x,
                   path[world.navigation_cursor].y - world.vehicle.y) < 2.0f)
            ++world.navigation_cursor;

        Waypoint previous{world.vehicle.x, world.vehicle.y};
        float remaining_distance = lookahead_distance;
        bool found_target = false;
        for (size_t index = world.navigation_cursor; index < path.size(); ++index)
        {
            const auto &next = path[index];
            const float segment_length =
                std::hypot(next.x - previous.x, next.y - previous.y);
            if (segment_length >= remaining_distance && segment_length > 1.0e-5f)
            {
                const float fraction = remaining_distance / segment_length;
                target = {
                    previous.x + (next.x - previous.x) * fraction,
                    previous.y + (next.y - previous.y) * fraction};
                found_target = true;
                break;
            }
            remaining_distance -= segment_length;
            previous = next;
        }
        if (!found_target)
            target = path.back();
    }

    const float delta_x = target.x - world.vehicle.x;
    const float delta_y = target.y - world.vehicle.y;
    const float forward = delta_x * std::cos(world.vehicle.heading) +
                          delta_y * std::sin(world.vehicle.heading);
    const float left = -delta_x * std::sin(world.vehicle.heading) +
                       delta_y * std::cos(world.vehicle.heading);
    const float bearing_error = std::atan2(left, forward);
    const float reverse_clearance = world.ray_distance(3.1415927f);
    if (!world.expert_reverse_active && std::abs(bearing_error) > 2.0f &&
        std::abs(world.vehicle.speed) < 0.8f && reverse_clearance > 3.0f)
    {
        world.expert_reverse_active = true;
        world.expert_reverse_maneuver_steps = 0;
        if (std::abs(std::abs(bearing_error) - 3.1415927f) < 0.25f)
        {
            const float left_clearance = world.ray_distance(1.5707963f);
            const float right_clearance = world.ray_distance(-1.5707963f);
            world.expert_reverse_turn_sign =
                left_clearance >= right_clearance ? 1.0f : -1.0f;
        }
        else
        {
            world.expert_reverse_turn_sign = bearing_error > 0.0f ? 1.0f : -1.0f;
        }
    }
    if (world.expert_reverse_active &&
        (std::abs(bearing_error) < 1.35f || world.expert_reverse_maneuver_steps >= 50 ||
         reverse_clearance < 2.0f))
        world.expert_reverse_active = false;

    const float curvature =
        2.0f * std::sin(bearing_error) / std::max(2.0f, lookahead_distance);
    const float desired_steering_angle = std::atan(world.vehicle.wheelbase() * curvature);
    const float max_steering =
        world.vehicle.max_steering_degrees * 0.0174532925f;
    const float steering = world.expert_reverse_active
                               ? -world.expert_reverse_turn_sign * 0.65f
                               : std::clamp(
                                     desired_steering_angle / max_steering, -1.0f, 1.0f);
    const float distance = world.distance_to_goal();
    const float stopping_distance = std::max(distance - 2.0f, 0.0f);
    float target_speed =
        std::min(7.0f, std::sqrt(2.0f * 1.2f * stopping_distance));
    target_speed = std::min(
        target_speed, std::sqrt(3.0f / std::max(std::abs(curvature), 0.01f)));
    if (distance <= goal_radius_m)
        target_speed = 0.0f;
    float drive = 0.0f;
    float brake = 0.0f;
    const float speed = world.vehicle.speed;
    if (world.expert_reverse_active && distance > goal_radius_m)
    {
        ++world.expert_reverse_maneuver_steps;
        ++world.expert_reverse_steps;
        target_speed = std::min(target_speed, 2.0f);
        if (speed > 0.25f)
            brake = std::clamp(speed * 0.35f, 0.0f, 0.8f);
        else if (speed > -target_speed)
            drive = -std::clamp(0.12f + (target_speed + speed) * 0.28f, 0.0f, 0.65f);
        else
            brake = std::clamp((-speed - target_speed) * 0.25f, 0.0f, 0.8f);
    }
    else if (distance <= goal_radius_m)
    {
        drive = 0.0f;
        brake = std::clamp(0.4f + std::abs(speed) * 0.35f, 0.4f, 1.0f);
    }
    else if (speed < -0.25f)
    {
        brake = std::clamp(-speed * 0.35f, 0.0f, 0.8f);
    }
    else
    {
        const float forward_speed = std::max(0.0f, speed);
        drive = forward_speed < target_speed - 0.1f
                    ? std::clamp(
                          0.12f + (target_speed - forward_speed) * 0.28f, 0.0f, 0.85f)
                    : 0.0f;
        brake = forward_speed > target_speed + 0.1f
                    ? std::clamp((forward_speed - target_speed) * 0.5f, 0.0f, 1.0f)
                    : 0.0f;
    }
    return apply_collision_safety_shield(world, {
        drive,
        brake,
        steering,
        {inverse_tanh_action(drive), inverse_tanh_action(2.0f * brake - 1.0f),
         inverse_tanh_action(steering)},
        0.0f,
        0.0f});
}

Action blend_with_navigation_expert(const Action &policy_action, const Action &expert_action)
{
    constexpr float policy_weight = 0.15f;
    const float expert_weight = 1.0f - policy_weight;
    return {
        expert_weight * expert_action.drive + policy_weight * policy_action.drive,
        expert_weight * expert_action.brake + policy_weight * policy_action.brake,
        expert_weight * expert_action.steering + policy_weight * policy_action.steering,
        policy_action.raw,
        policy_action.log_probability,
        policy_action.value};
}

Action apply_collision_safety_shield(const World &world, Action action)
{
        const float speed = std::abs(world.vehicle.speed);
        const bool reversing =
            world.vehicle.speed < -0.15f ||
            (std::abs(world.vehicle.speed) <= 0.15f && action.drive < 0.0f);
        if ((world.vehicle.speed > 0.25f && action.drive < -0.05f) ||
            (world.vehicle.speed < -0.25f && action.drive > 0.05f))
        {
            action.drive = 0.0f;
            action.brake = 1.0f;
        }

        const float stopping_distance =
            speed * 0.25f + speed * speed / (2.0f * 6.0f) + 0.75f;
        const float prediction_distance = std::clamp(
            stopping_distance + 1.0f, 3.0f, max_sensor_distance);
        const float signed_step = reversing ? -0.25f : 0.25f;
        const float steering_angle =
            action.steering * world.vehicle.max_steering_degrees * 0.0174532925f;
        const float curvature = std::tan(steering_angle) / world.vehicle.wheelbase();
        const float r = world.vehicle.physics.vehicle_radius_m;
        float x = world.vehicle.x;
        float y = world.vehicle.y;
        float heading = world.vehicle.heading;
        float clearance = max_sensor_distance;
        const int samples = static_cast<int>(std::ceil(prediction_distance / 0.25f));
        for (int sample = 0; sample < samples; ++sample)
        {
            const float heading_change = signed_step * curvature;
            const float mid_heading = heading + heading_change * 0.5f;
            x += signed_step * std::cos(mid_heading);
            y += signed_step * std::sin(mid_heading);
            heading += heading_change;
            clearance = std::min(
                clearance,
                std::min(
                    std::min(x - r, map_size - r - x),
                    std::min(y - r, map_size - r - y)));
            for (const auto &obstacle : world.obstacles)
            {
                clearance = std::min(
                    clearance,
                    std::hypot(x - obstacle.x, y - obstacle.y) -
                        obstacle.radius - r);
            }
        }

        const float safe_distance = std::max(0.0f, clearance - 0.75f);
        const float safe_speed = std::sqrt(2.0f * 6.0f * safe_distance);
        if (safe_distance <= 0.05f || speed > safe_speed + 0.15f)
        {
            action.drive = 0.0f;
            action.brake = 1.0f;
        }

        action.raw = {
            inverse_tanh_action(action.drive),
            inverse_tanh_action(2.0f * action.brake - 1.0f),
            inverse_tanh_action(action.steering)};
        return action;
}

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
        {
            torch::NoGradGuard no_grad;
            actor_output->bias[0].fill_(0.5f);
            actor_output->bias[1].fill_(-2.0f);
            actor_output->bias[2].zero_();
        }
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
    std::array<uint64_t, 3> stage_episodes{};
    std::array<uint64_t, 3> stage_successes{};
    int last_stage = fixed_task_stage;
};

struct CurriculumProgress
{
    int stage = fixed_task_stage;
    uint64_t stage_episodes = 0;
    int passing_evaluations = 0;
    float curriculum_difficulty = 0.05f;
    uint64_t curriculum_window_episodes = 0;
    uint64_t curriculum_window_successes = 0;
    float goal_x = 0.0f;
    float goal_y = 0.0f;
    int obstacle_count = 0;
    float mass_kg = 0.0f;
    float steering_degrees = 0.0f;
};

TrainingHistory read_training_history(const std::filesystem::path &path)
{
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error("기존 주행 결과를 읽을 수 없습니다: " + path.string());

    std::string line;
    if (!std::getline(file, line) || line != metrics_header)
        throw std::runtime_error("단계별 주행 결과 CSV 헤더가 올바르지 않습니다.");

    TrainingHistory history;
    int previous_stage = fixed_task_stage;
    while (std::getline(file, line))
    {
        std::stringstream row(line);
        std::vector<std::string> fields;
        std::string field;
        while (std::getline(row, field, ','))
            fields.push_back(field);
        if (fields.size() != 16)
            throw std::runtime_error("기존 주행 결과 CSV에 잘못된 행이 있습니다.");

        size_t parsed = 0;
        const auto episode = std::stoull(fields[0], &parsed);
        if (parsed != fields[0].size() || episode != history.episodes + 1)
            throw std::runtime_error("기존 주행 결과의 에피소드 번호가 연속적이지 않습니다.");
        const int success = std::stoi(fields[7], &parsed);
        if (parsed != fields[7].size() || (success != 0 && success != 1))
            throw std::runtime_error("기존 주행 결과의 도착 여부가 올바르지 않습니다.");
        const int stage = std::stoi(fields[12], &parsed);
        if (parsed != fields[12].size() || stage < fixed_task_stage ||
            stage > diverse_maps_stage || stage < previous_stage ||
            stage > previous_stage + 1)
            throw std::runtime_error("주행 결과의 학습 단계가 올바르지 않습니다.");
        const int expert_success = std::stoi(fields[13], &parsed);
        if (parsed != fields[13].size() || (expert_success != 0 && expert_success != 1))
            throw std::runtime_error("전문가 시범의 도착 여부가 올바르지 않습니다.");
        const int reverse_demo_success = std::stoi(fields[14], &parsed);
        if (parsed != fields[14].size() ||
            (reverse_demo_success != 0 && reverse_demo_success != 1))
            throw std::runtime_error("후진 전문가 시범의 도착 여부가 올바르지 않습니다.");
        const auto reverse_steps = std::stoull(fields[15], &parsed);
        if (parsed != fields[15].size() || reverse_steps > max_episode_steps)
            throw std::runtime_error("후진 전문가 시범의 단계 수가 올바르지 않습니다.");
        previous_stage = stage;
        history.last_stage = stage;
        ++history.episodes;
        history.successes += success == 1 ? 1U : 0U;
        ++history.stage_episodes[static_cast<size_t>(stage)];
        history.stage_successes[static_cast<size_t>(stage)] += success == 1 ? 1U : 0U;
    }
    return history;
}

CurriculumProgress read_curriculum_progress(
    const std::filesystem::path &path, float goal_x, float goal_y,
    int obstacle_count, float mass_kg, float steering_degrees)
{
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error("단계별 학습 상태 파일을 열 수 없습니다: " + path.string());

    std::string line;
    if (!std::getline(file, line))
        throw std::runtime_error("단계별 학습 상태 파일이 비어 있습니다.");
    std::stringstream row(line);
    std::vector<std::string> fields;
    std::string field;
    while (std::getline(row, field, ','))
        fields.push_back(field);
    if (fields.size() != 12 || fields[0] != "3")
        throw std::runtime_error("단계별 학습 상태 파일 형식이 올바르지 않습니다.");

    CurriculumProgress progress;
    size_t parsed = 0;
    progress.stage = std::stoi(fields[1], &parsed);
    if (parsed != fields[1].size() || progress.stage < fixed_task_stage ||
        progress.stage > completed_training_stage)
        throw std::runtime_error("저장된 학습 단계가 올바르지 않습니다.");
    progress.stage_episodes = std::stoull(fields[2], &parsed);
    if (parsed != fields[2].size())
        throw std::runtime_error("저장된 단계 에피소드 수가 올바르지 않습니다.");
    progress.passing_evaluations = std::stoi(fields[3], &parsed);
    if (parsed != fields[3].size() || progress.passing_evaluations < 0 ||
        progress.passing_evaluations > 1)
        throw std::runtime_error("저장된 단계 평가 횟수가 올바르지 않습니다.");
    progress.curriculum_difficulty = std::stof(fields[4], &parsed);
    if (parsed != fields[4].size() || !std::isfinite(progress.curriculum_difficulty) ||
        progress.curriculum_difficulty < 0.05f || progress.curriculum_difficulty > 1.0f)
        throw std::runtime_error("저장된 적응형 난이도가 올바르지 않습니다.");
    progress.curriculum_window_episodes = std::stoull(fields[5], &parsed);
    if (parsed != fields[5].size() || progress.curriculum_window_episodes >= curriculum_window_size)
        throw std::runtime_error("저장된 난이도 평가 에피소드 수가 올바르지 않습니다.");
    progress.curriculum_window_successes = std::stoull(fields[6], &parsed);
    if (parsed != fields[6].size() ||
        progress.curriculum_window_successes > progress.curriculum_window_episodes)
        throw std::runtime_error("저장된 난이도 평가 성공 수가 올바르지 않습니다.");
    progress.goal_x = std::stof(fields[7]);
    progress.goal_y = std::stof(fields[8]);
    progress.obstacle_count = std::stoi(fields[9]);
    progress.mass_kg = std::stof(fields[10]);
    progress.steering_degrees = std::stof(fields[11]);
    if (std::abs(progress.goal_x - goal_x) > 1.0e-4f ||
        std::abs(progress.goal_y - goal_y) > 1.0e-4f ||
        progress.obstacle_count != obstacle_count ||
        std::abs(progress.mass_kg - mass_kg) > 1.0e-4f ||
        std::abs(progress.steering_degrees - steering_degrees) > 1.0e-4f)
        throw std::invalid_argument(
            "이어 학습은 이전 학습과 같은 목적지, 장애물 수, 차량 질량, 조향각을 사용해야 합니다.");
    return progress;
}

void write_curriculum_progress(
    const std::filesystem::path &path, const CurriculumProgress &progress)
{
    std::ofstream file(path, std::ios::trunc);
    if (!file)
        throw std::runtime_error("단계별 학습 상태 파일을 열 수 없습니다: " + path.string());
    file << "3," << progress.stage << ',' << progress.stage_episodes << ','
         << progress.passing_evaluations << ',' << std::setprecision(9)
         << progress.curriculum_difficulty << ',' << progress.curriculum_window_episodes
         << ',' << progress.curriculum_window_successes << ',' << progress.goal_x << ','
         << progress.goal_y << ',' << progress.obstacle_count << ',' << progress.mass_kg
         << ',' << progress.steering_degrees << '\n';
    if (!file)
        throw std::runtime_error("단계별 학습 상태 파일 쓰기에 실패했습니다.");
}

const char *training_stage_name(int stage)
{
    switch (stage)
    {
    case fixed_task_stage:
        return "기본 목적지 숙달";
    case nearby_maps_stage:
        return "주변 맵 일반화";
    case diverse_maps_stage:
        return "전체 맵 일반화";
    case completed_training_stage:
        return "모든 단계 완료";
    default:
        throw std::invalid_argument("학습 단계가 올바르지 않습니다.");
    }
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

void validate_vehicle_physics(const VehiclePhysics &p)
{
    const auto check = [](float value, float min_v, float max_v, const char *name)
    {
        if (!std::isfinite(value) || value < min_v || value > max_v)
            throw std::invalid_argument(std::string(name) + " 값이 유효 범위를 벗어났습니다.");
    };
    check(p.mass_kg, 500.0f, 8000.0f, "차량 질량(kg)");
    check(p.max_steering_degrees, 10.0f, 45.0f, "최대 조향각(도)");
    check(p.vehicle_radius_m, 0.5f, 4.0f, "차량 반경(m)");
    check(p.front_axle_distance_m, 0.4f, 4.0f, "전축 거리(m)");
    check(p.rear_axle_distance_m, 0.4f, 4.0f, "후축 거리(m)");
    check(p.steering_time_constant_s, 0.05f, 1.0f, "조향 시정수(s)");
    check(p.tire_friction_coefficient, 0.2f, 2.0f, "타이어 마찰계수");
    check(p.front_cornering_stiffness_n_rad, 10000.0f, 200000.0f, "전륜 코너링 강성(N/rad)");
    check(p.rear_cornering_stiffness_n_rad, 10000.0f, 200000.0f, "후륜 코너링 강성(N/rad)");
    check(p.rolling_resistance_coeff, 0.001f, 0.1f, "구름 저항 계수");
    check(p.aero_drag_coeff, 0.05f, 3.0f, "공기 저항 계수");
    check(p.max_drive_force_n, 1000.0f, 30000.0f, "최대 전진 구동력(N)");
    check(p.max_reverse_force_n, 500.0f, 15000.0f, "최대 후진 구동력(N)");
    check(p.max_brake_force_n, 2000.0f, 50000.0f, "최대 제동력(N)");
    check(p.max_forward_speed_mps, 5.0f, 60.0f, "최대 전진 속도(m/s)");
    check(p.max_reverse_speed_mps, 2.0f, 20.0f, "최대 후진 속도(m/s)");
}

void validate_config(int episodes, int obstacle_count, float goal_x, float goal_y,
                     const VehiclePhysics &physics)
{
    if (episodes < 1 || episodes > 5000)
        throw std::invalid_argument("에피소드 수는 1~5000 범위여야 합니다.");
    if (obstacle_count < 0 || obstacle_count > static_cast<int>(max_obstacles))
        throw std::invalid_argument("장애물 수는 0~64 범위여야 합니다.");
    if (!std::isfinite(goal_x) || !std::isfinite(goal_y) ||
        goal_x < 10.0f || goal_x > 95.0f || goal_y < 10.0f || goal_y > 95.0f)
        throw std::invalid_argument("목적지 좌표는 맵 안쪽 10~95m 범위여야 합니다.");
    validate_vehicle_physics(physics);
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

struct EvaluationScenario
{
    uint32_t seed;
    int obstacle_count;
    float goal_x;
    float goal_y;
    bool hard;
    float start_heading = 0.0f;
    bool reverse_required = false;
};

struct PolicyEvaluation
{
    uint32_t successes = 0;
    uint32_t reverse_scenarios = 0;
    uint32_t reverse_successes = 0;
    uint32_t collisions = 0;
    uint32_t hard_scenarios = 0;
    uint32_t hard_successes = 0;
    double average_goal_distance = 0.0;
    bool cancelled = false;
};

PolicyEvaluation evaluate_policy(
    DrivingPolicy &policy, const std::vector<EvaluationScenario> &scenarios,
    const VehiclePhysics &physics)
{
    PolicyEvaluation evaluation;
    torch::NoGradGuard no_grad;
    for (const auto &scenario : scenarios)
    {
        if (is_training_cancel_requested(1))
        {
            evaluation.cancelled = true;
            return evaluation;
        }
        World world(
            scenario.seed, scenario.obstacle_count, scenario.goal_x, scenario.goal_y,
            physics);
        world.vehicle.heading = scenario.start_heading;
        world.navigation_path = plan_navigation_path(world);
        for (int step = 0; step < max_episode_steps && !world.done; ++step)
        {
            if (is_training_cancel_requested(1))
            {
                evaluation.cancelled = true;
                return evaluation;
            }
            const auto expert_action = navigation_expert_action(world);
            const auto action = blend_with_navigation_expert(
                infer_action(policy, world.observation()), expert_action);
            world.step(action.drive, action.brake, action.steering);
        }
        if (scenario.reverse_required)
        {
            ++evaluation.reverse_scenarios;
            evaluation.reverse_successes += world.success ? 1U : 0U;
        }
        else
        {
            evaluation.successes += world.success ? 1U : 0U;
        }
        evaluation.collisions += world.collisions;
        if (scenario.hard)
        {
            ++evaluation.hard_scenarios;
            evaluation.hard_successes += world.success ? 1U : 0U;
        }
        evaluation.average_goal_distance += world.distance_to_goal();
    }
    if (!scenarios.empty())
        evaluation.average_goal_distance /= scenarios.size();
    return evaluation;
}

bool evaluation_is_better(const PolicyEvaluation &candidate, const PolicyEvaluation &best)
{
    if (candidate.successes != best.successes)
        return candidate.successes > best.successes;
    if (candidate.reverse_successes != best.reverse_successes)
        return candidate.reverse_successes > best.reverse_successes;
    if (std::abs(candidate.average_goal_distance - best.average_goal_distance) > 0.01)
        return candidate.average_goal_distance < best.average_goal_distance;
    return candidate.collisions < best.collisions;
}

std::string serialize_policy(DrivingPolicy &policy)
{
    torch::serialize::OutputArchive archive;
    policy->save(archive);
    std::ostringstream stream(std::ios::out | std::ios::binary);
    archive.save_to(stream);
    return stream.str();
}

void restore_policy(DrivingPolicy &policy, const std::string &state)
{
    torch::serialize::InputArchive archive;
    std::istringstream stream(state, std::ios::in | std::ios::binary);
    archive.load_from(stream);
    policy->load(archive);
}

std::vector<EvaluationScenario> make_evaluation_scenarios(
    int stage, size_t count, uint32_t seed, float goal_x, float goal_y,
    int obstacle_count)
{
    std::mt19937 random(seed);
    std::uniform_real_distribution<float> map_position(10.0f, 95.0f);
    std::vector<EvaluationScenario> scenarios;
    scenarios.reserve(count);
    const int hard_min_obstacles = std::min(
        obstacle_count, std::max(1, static_cast<int>(std::ceil(obstacle_count * 0.7f))));
    for (size_t index = 0; index < count; ++index)
    {
        float scenario_goal_x = goal_x;
        float scenario_goal_y = goal_y;
        int scenario_obstacles = obstacle_count;
        bool hard = false;
        if (stage == nearby_maps_stage)
        {
            const float min_x = std::max(10.0f, goal_x - 10.0f);
            const float max_x = std::min(95.0f, goal_x + 10.0f);
            const float min_y = std::max(10.0f, goal_y - 10.0f);
            const float max_y = std::min(95.0f, goal_y + 10.0f);
            std::uniform_real_distribution<float> nearby_x(min_x, max_x);
            std::uniform_real_distribution<float> nearby_y(min_y, max_y);
            do
            {
                scenario_goal_x = nearby_x(random);
                scenario_goal_y = nearby_y(random);
            } while (std::hypot(scenario_goal_x - 8.0f, scenario_goal_y - 8.0f) <= 10.0f);
            const int min_obstacles = std::max(0, obstacle_count - 4);
            std::uniform_int_distribution<int> nearby_obstacles(
                min_obstacles, obstacle_count);
            scenario_obstacles = nearby_obstacles(random);
        }
        else if (stage == diverse_maps_stage)
        {
            if (index % 4 == 0)
            {
                do
                {
                    scenario_goal_x = map_position(random);
                    scenario_goal_y = map_position(random);
                } while (std::hypot(scenario_goal_x - 8.0f, scenario_goal_y - 8.0f) <= 70.0f);
                std::uniform_int_distribution<int> hard_obstacles(
                    hard_min_obstacles, obstacle_count);
                scenario_obstacles = hard_obstacles(random);
                hard = true;
            }
            else
            {
                do
                {
                    scenario_goal_x = map_position(random);
                    scenario_goal_y = map_position(random);
                } while (std::hypot(scenario_goal_x - 8.0f, scenario_goal_y - 8.0f) <= 10.0f);
                std::uniform_int_distribution<int> all_obstacles(0, obstacle_count);
                scenario_obstacles = all_obstacles(random);
            }
        }
        scenarios.push_back(
            {random(), scenario_obstacles, scenario_goal_x, scenario_goal_y, hard, 0.0f, false});
    }
    return scenarios;
}

std::vector<EvaluationScenario> make_reverse_scenarios(
    size_t count, uint32_t seed, float goal_x, float goal_y, int obstacle_count)
{
    std::mt19937 random(seed);
    std::vector<EvaluationScenario> scenarios;
    scenarios.reserve(count);
    const float goal_bearing = std::atan2(goal_y - 8.0f, goal_x - 8.0f);
    const float reverse_heading = std::remainder(goal_bearing + 3.1415927f, 6.2831853f);
    for (size_t index = 0; index < count; ++index)
    {
        scenarios.push_back(
            {random(), obstacle_count, goal_x, goal_y, false, reverse_heading, true});
    }
    return scenarios;
}

struct Transition
{
    std::array<float, state_size> state;
    std::array<float, 3> action;
    float log_probability;
    float value;
    float reward;
    bool terminal;
};

struct ExpertExample
{
    std::array<float, state_size> state;
    std::array<float, 3> target_action;
};

void optimize_policy(DrivingPolicy &policy, torch::optim::Adam &optimizer,
                     const std::vector<Transition> &trajectory,
                     const std::vector<ExpertExample> &expert_examples)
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
        const bool terminal = trajectory[index].terminal;
        const float next_value =
            !terminal && index + 1 < count ? values[index + 1] : 0.0f;
        const float delta = rewards[index] + gamma * next_value - values[index];
        accumulated_advantage =
            terminal ? delta : delta + gamma * lambda * accumulated_advantage;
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
    torch::Tensor expert_state_tensor;
    torch::Tensor expert_action_tensor;
    if (!expert_examples.empty())
    {
        std::vector<float> expert_states(expert_examples.size() * state_size);
        std::vector<float> expert_actions(expert_examples.size() * 3);
        for (size_t index = 0; index < expert_examples.size(); ++index)
        {
            std::copy(
                expert_examples[index].state.begin(), expert_examples[index].state.end(),
                expert_states.begin() + index * state_size);
            std::copy(
                expert_examples[index].target_action.begin(),
                expert_examples[index].target_action.end(),
                expert_actions.begin() + index * 3);
        }
        expert_state_tensor = torch::from_blob(
                                  expert_states.data(),
                                  {static_cast<int64_t>(expert_examples.size()),
                                   static_cast<int64_t>(state_size)},
                                  options)
                                  .clone();
        expert_action_tensor =
            torch::from_blob(
                expert_actions.data(),
                {static_cast<int64_t>(expert_examples.size()), 3}, options)
                .clone();
    }

    constexpr int epochs = 4;
    constexpr int batch_size = 64;
    constexpr float target_kl = 0.03f;
    constexpr float behavior_cloning_weight = 0.5f;
    bool stop_optimization = false;
    for (int epoch = 0; epoch < epochs && !stop_optimization; ++epoch)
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
            auto log_ratio =
                (-0.5f * (normalized.pow(2) + 2.0f * log_std +
                          std::log(6.2831853072f)))
                    .sum(1) -
                batch_old_log;
            auto ratio = torch::exp(log_ratio);
            const float approximate_kl =
                ((ratio - 1.0f) - log_ratio).mean().item<float>();
            if (approximate_kl > target_kl)
            {
                stop_optimization = true;
                break;
            }
            auto unclipped = ratio * batch_advantages;
            auto clipped = torch::clamp(ratio, 0.8f, 1.2f) * batch_advantages;
            auto policy_loss = -torch::minimum(unclipped, clipped).mean();
            auto value_loss = torch::mse_loss(output.second.squeeze(1), batch_returns);
            auto entropy =
                (log_std + 0.5f * std::log(6.2831853072f * 2.7182818284f)).sum();
            auto loss = policy_loss + 0.5f * value_loss - 0.01f * entropy;
            if (!expert_examples.empty())
            {
                const auto expert_indices = torch::randint(
                    static_cast<int64_t>(expert_examples.size()),
                    {end - start}, torch::TensorOptions().dtype(torch::kLong));
                const auto expert_output =
                    policy->forward(expert_state_tensor.index_select(0, expert_indices));
                const auto expert_targets =
                    expert_action_tensor.index_select(0, expert_indices);
                loss += behavior_cloning_weight *
                        torch::mse_loss(expert_output.first, expert_targets);
            }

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
DRIVING_EXPORT int run_driving_training_with_physics(
    const char *output_directory, int episodes, int obstacle_count, uint32_t training_seed,
    float goal_x, float goal_y, const VehiclePhysics *physics_ptr, int resume,
    LogCallback callback, void *user_data, char *error_buffer, size_t error_capacity) noexcept
{
    try
    {
        if (!output_directory)
            throw std::invalid_argument("학습 결과 경로가 null입니다.");
        if (!physics_ptr)
            throw std::invalid_argument("차량 물성 설정이 null입니다.");
        if (resume != 0 && resume != 1)
            throw std::invalid_argument("이어 학습 여부가 올바르지 않습니다.");
        const VehiclePhysics physics = *physics_ptr;
        const float mass_kg = physics.mass_kg;
        const float steering_degrees = physics.max_steering_degrees;
        validate_config(episodes, obstacle_count, goal_x, goal_y, physics);
        const auto output_path = std::filesystem::u8path(output_directory);
        std::filesystem::create_directories(output_path);
        const auto metrics_path = output_path / "driving_curriculum_metrics_v3.csv";
        const auto model_path = output_path / "driving_policy_stage_v3.pt";
        const auto best_model_path = output_path / "driving_best_policy_stage_v3.pt";
        const auto optimizer_path = output_path / "driving_optimizer_stage_v3.pt";
        const auto curriculum_path = output_path / "driving_curriculum_state_v3.csv";
        const auto physics_path = output_path / physics_config_filename;
        const auto warm_start_model_path =
            output_path / "driving_best_policy_stage_v2.pt";
        const auto warm_start_latest_model_path =
            output_path / "driving_policy_stage_v2.pt";
        TrainingHistory history;
        CurriculumProgress progress;
        progress.goal_x = goal_x;
        progress.goal_y = goal_y;
        progress.obstacle_count = obstacle_count;
        progress.mass_kg = mass_kg;
        progress.steering_degrees = steering_degrees;
        if (resume != 0)
        {
            if (!std::filesystem::is_regular_file(model_path) ||
                !std::filesystem::is_regular_file(curriculum_path))
                throw std::runtime_error("단계별 학습 모델과 상태 파일이 필요합니다.");
            if (std::filesystem::is_regular_file(physics_path))
            {
                const auto saved_physics = read_vehicle_physics_file(physics_path);
                if (!physics_matches(saved_physics, physics))
                    throw std::invalid_argument(
                        "이어 학습은 이전 학습과 동일한 차량 물성 설정을 사용해야 합니다.");
            }
            history = read_training_history(metrics_path);
            progress = read_curriculum_progress(
                curriculum_path, goal_x, goal_y, obstacle_count, mass_kg, steering_degrees);
            if (progress.stage <= diverse_maps_stage)
            {
                if (progress.stage == history.last_stage)
                {
                    progress.stage_episodes =
                        history.stage_episodes[static_cast<size_t>(progress.stage)];
                }
                else if (progress.stage != history.last_stage + 1 ||
                         progress.stage_episodes != 0)
                {
                    throw std::runtime_error("단계별 학습 이력과 상태 파일이 일치하지 않습니다.");
                }
            }
            else if (progress.stage != diverse_maps_stage + 1 ||
                     history.last_stage != diverse_maps_stage)
            {
                throw std::runtime_error("완료된 학습 단계와 결과 이력이 일치하지 않습니다.");
            }
        }
        std::ofstream metrics(
            metrics_path, resume != 0 ? std::ios::app : std::ios::trunc);
        if (!metrics)
            throw std::runtime_error("주행 학습 결과 CSV를 열 수 없습니다.");
        if (resume == 0)
            metrics << metrics_header << '\n';

        DrivingPolicy policy;
        bool initialized_from_v2 = false;
        if (resume != 0)
        {
            torch::serialize::InputArchive archive;
            archive.load_from(model_path.string());
            policy->load(archive);
        }
        else if (std::filesystem::is_regular_file(warm_start_model_path) ||
                 std::filesystem::is_regular_file(warm_start_latest_model_path))
        {
            torch::serialize::InputArchive archive;
            const auto &warm_start_path =
                std::filesystem::is_regular_file(warm_start_model_path)
                    ? warm_start_model_path
                    : warm_start_latest_model_path;
            archive.load_from(warm_start_path.string());
            policy->load(archive);
            initialized_from_v2 = true;
            emit_log(callback, user_data,
                     "완료된 v2 정책을 불러와 후진 기동 시범으로 미세 조정합니다. 최적화 상태는 새로 시작합니다.");
        }
        constexpr double learning_rate = 0.0001;
        torch::optim::Adam optimizer(
            policy->parameters(), torch::optim::AdamOptions(learning_rate));
        if (resume != 0 && std::filesystem::is_regular_file(optimizer_path))
        {
            torch::serialize::InputArchive archive;
            archive.load_from(optimizer_path.string());
            optimizer.load(archive);
        }
        else if (resume != 0)
        {
            emit_log(callback, user_data,
                     "최적화 상태가 없어 정책 가중치만 이어받고 Adam 상태는 새로 시작합니다.");
        }
        for (auto &parameter_group : optimizer.param_groups())
            parameter_group.options().set_lr(learning_rate);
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
            write_curriculum_progress(curriculum_path, progress);
            write_vehicle_physics_file(physics_path, physics);
        };
        if (progress.stage == completed_training_stage)
        {
            emit_log(callback, user_data, "모든 단계의 승급 기준을 이미 달성했습니다.");
            return 0;
        }
        const uint64_t starting_episode_count = history.episodes;
        std::mt19937 random(training_seed + static_cast<uint32_t>(starting_episode_count));
        uint64_t total_episodes = starting_episode_count + static_cast<uint64_t>(episodes);
        std::ostringstream start_message;
        if (resume != 0)
            start_message << "전진·후진 학습 이어가기: ";
        else if (initialized_from_v2)
            start_message << "v2 모델 기반 전진·후진 미세 조정 시작: ";
        else
            start_message << "무작위 초기화 전진·후진 기본 학습 시작: ";
        start_message << training_stage_name(progress.stage) << " | " << episodes
                      << " 에피소드, 목적지 (" << goal_x << ", " << goal_y
                      << ")m, 최대 장애물 " << obstacle_count << "개, 시드 "
                      << training_seed;
        emit_log(callback, user_data, start_message.str());

        std::uniform_real_distribution<float> goal_position(10.0f, 95.0f);
        auto checkpoint_scenarios = make_evaluation_scenarios(
            fixed_task_stage, checkpoint_validation_scenarios, 0xDEADBEEFu,
            goal_x, goal_y, obstacle_count);
        const auto checkpoint_reverse = make_reverse_scenarios(
            checkpoint_reverse_scenarios, 0xBAADF00Du, goal_x, goal_y, obstacle_count);
        checkpoint_scenarios.insert(
            checkpoint_scenarios.end(), checkpoint_reverse.begin(), checkpoint_reverse.end());
        if (!std::filesystem::is_regular_file(best_model_path))
        {
            torch::serialize::OutputArchive archive;
            policy->save(archive);
            archive.save_to(best_model_path.string());
        }
        auto current_evaluation = evaluate_policy(
            policy, checkpoint_scenarios, physics);
        if (current_evaluation.cancelled)
        {
            save_training_state();
            emit_log(callback, user_data, "초기 학습 정책 평가가 취소되어 학습을 중지했습니다.");
            return 2;
        }
        PolicyEvaluation best_evaluation = current_evaluation;
        if (std::filesystem::is_regular_file(best_model_path))
        {
            DrivingPolicy saved_best_policy;
            torch::serialize::InputArchive archive;
            archive.load_from(best_model_path.string());
            saved_best_policy->load(archive);
            best_evaluation = evaluate_policy(
                saved_best_policy, checkpoint_scenarios, physics);
            if (best_evaluation.cancelled)
            {
                save_training_state();
                emit_log(callback, user_data, "초기 최고 정책 평가가 취소되어 학습을 중지했습니다.");
                return 2;
            }
        }
        if (!std::filesystem::is_regular_file(best_model_path) ||
            evaluation_is_better(current_evaluation, best_evaluation))
        {
            best_evaluation = current_evaluation;
            torch::serialize::OutputArchive archive;
            policy->save(archive);
            archive.save_to(best_model_path.string());
        }
        std::ostringstream initial_evaluation;
        initial_evaluation << "현재 정책 고정 평가 기본 "
                           << current_evaluation.successes << "/"
                           << checkpoint_validation_scenarios << " | 후진 "
                           << current_evaluation.reverse_successes << "/"
                           << checkpoint_reverse_scenarios << " | 평균 목적지 거리 "
                           << std::fixed << std::setprecision(1)
                           << current_evaluation.average_goal_distance << "m | 보관 최고 "
                           << best_evaluation.successes << "/"
                           << checkpoint_validation_scenarios << " · 후진 "
                           << best_evaluation.reverse_successes << "/"
                           << checkpoint_reverse_scenarios;
        emit_log(callback, user_data, initial_evaluation.str());

        save_training_state();
        std::deque<bool> recent_successes;
        std::vector<Transition> pending_rollout;
        pending_rollout.reserve(ppo_rollout_episodes * max_episode_steps);
        std::vector<ExpertExample> pending_expert_examples;
        pending_expert_examples.reserve(ppo_rollout_episodes * max_episode_steps);
        size_t pending_rollout_episodes = 0;
        const auto optimize_pending_rollout = [&]()
        {
            if (!pending_rollout.empty())
            {
                optimize_policy(
                    policy, optimizer, pending_rollout, pending_expert_examples);
                pending_rollout.clear();
                pending_expert_examples.clear();
                pending_rollout_episodes = 0;
            }
        };
        for (int episode = 1; episode <= episodes; ++episode)
        {
            if (is_training_cancel_requested(1))
            {
                optimize_pending_rollout();
                save_training_state();
                emit_log(callback, user_data,
                         "중지 요청을 받아 완료한 에피소드의 학습 결과와 정책을 저장했습니다.");
                return 2;
            }
            const uint32_t episode_seed = random();
            const uint64_t episode_number =
                starting_episode_count + static_cast<uint64_t>(episode);
            float episode_goal_x = goal_x;
            float episode_goal_y = goal_y;
            int episode_obstacle_count = obstacle_count;
            const int episode_stage = progress.stage;
            bool fixed_task_challenge = false;
            std::uniform_int_distribution<int> percent_distribution(0, 99);
            const auto random_goal = [&](float minimum_distance)
            {
                float sampled_x = 0.0f;
                float sampled_y = 0.0f;
                do
                {
                    sampled_x = goal_position(random);
                    sampled_y = goal_position(random);
                } while (std::hypot(sampled_x - 8.0f, sampled_y - 8.0f) <= minimum_distance);
                return std::array<float, 2>{sampled_x, sampled_y};
            };
            if (episode_stage == fixed_task_stage)
            {
                const float difficulty = progress.curriculum_difficulty;
                fixed_task_challenge = progress.stage_episodes % 10 == 9;
                const float goal_delta_x = goal_x - 8.0f;
                const float goal_delta_y = goal_y - 8.0f;
                const float goal_distance = std::hypot(goal_delta_x, goal_delta_y);
                if (!fixed_task_challenge && goal_distance > 0.0f)
                {
                    const float starting_goal_distance = std::min(8.0f, goal_distance);
                    const float training_goal_distance =
                        starting_goal_distance +
                        (goal_distance - starting_goal_distance) * difficulty;
                    episode_goal_x =
                        8.0f + goal_delta_x * training_goal_distance / goal_distance;
                    episode_goal_y =
                        8.0f + goal_delta_y * training_goal_distance / goal_distance;
                    episode_obstacle_count = static_cast<int>(
                        std::floor(obstacle_count * difficulty));
                }
            }
            else if (episode_stage == nearby_maps_stage)
            {
                if (percent_distribution(random) < 25)
                {
                    episode_obstacle_count = obstacle_count;
                }
                else
                {
                    const float min_x = std::max(10.0f, goal_x - 10.0f);
                    const float max_x = std::min(95.0f, goal_x + 10.0f);
                    const float min_y = std::max(10.0f, goal_y - 10.0f);
                    const float max_y = std::min(95.0f, goal_y + 10.0f);
                    std::uniform_real_distribution<float> nearby_x(min_x, max_x);
                    std::uniform_real_distribution<float> nearby_y(min_y, max_y);
                    do
                    {
                        episode_goal_x = nearby_x(random);
                        episode_goal_y = nearby_y(random);
                    } while (std::hypot(episode_goal_x - 8.0f, episode_goal_y - 8.0f) <= 10.0f);
                    const int min_obstacles = std::max(0, obstacle_count - 4);
                    std::uniform_int_distribution<int> nearby_obstacles(
                        min_obstacles, obstacle_count);
                    episode_obstacle_count = nearby_obstacles(random);
                }
            }
            else
            {
                const int sample_kind = percent_distribution(random);
                if (sample_kind < 25)
                {
                    episode_obstacle_count = obstacle_count;
                }
                else if (sample_kind < 45)
                {
                    const auto sampled_goal = random_goal(70.0f);
                    episode_goal_x = sampled_goal[0];
                    episode_goal_y = sampled_goal[1];
                    const int hard_min_obstacles = std::min(
                        obstacle_count,
                        std::max(1, static_cast<int>(std::ceil(obstacle_count * 0.7f))));
                    std::uniform_int_distribution<int> hard_obstacles(
                        hard_min_obstacles, obstacle_count);
                    episode_obstacle_count = hard_obstacles(random);
                }
                else
                {
                    const auto sampled_goal = random_goal(10.0f);
                    episode_goal_x = sampled_goal[0];
                    episode_goal_y = sampled_goal[1];
                    std::uniform_int_distribution<int> all_obstacles(0, obstacle_count);
                    episode_obstacle_count = all_obstacles(random);
                }
            }
            const float episode_mass = mass_kg;
            const float episode_steering = steering_degrees;
            World world(
                episode_seed, episode_obstacle_count, episode_goal_x, episode_goal_y,
                physics);
            world.navigation_path = plan_navigation_path(world);
            std::vector<ExpertExample> expert_trajectory;
            expert_trajectory.reserve(max_episode_steps);
            bool expert_success = false;
            bool reverse_demo_success = false;
            uint32_t reverse_demo_steps = 0;
            if (!world.navigation_path.empty())
            {
                World expert_world(
                    episode_seed, episode_obstacle_count, episode_goal_x, episode_goal_y,
                    physics);
                expert_world.navigation_path = world.navigation_path;
                for (int step = 0; step < max_episode_steps && !expert_world.done; ++step)
                {
                    const auto state = expert_world.observation();
                    const auto expert_action = navigation_expert_action(expert_world);
                    const auto result = expert_world.step(
                        expert_action.drive, expert_action.brake, expert_action.steering);
                    expert_trajectory.push_back({state, expert_action.raw});
                    if (result.done)
                        break;
                }
                expert_success = expert_world.success;

                World reverse_world(
                    episode_seed, episode_obstacle_count, episode_goal_x, episode_goal_y,
                    physics);
                const float goal_bearing =
                    std::atan2(episode_goal_y - reverse_world.vehicle.y,
                               episode_goal_x - reverse_world.vehicle.x);
                reverse_world.vehicle.heading =
                    std::remainder(goal_bearing + 3.1415927f, 6.2831853f);
                reverse_world.navigation_path = plan_navigation_path(reverse_world);
                if (!reverse_world.navigation_path.empty())
                {
                    for (int step = 0; step < max_episode_steps && !reverse_world.done; ++step)
                    {
                        const auto state = reverse_world.observation();
                        const auto reverse_action = navigation_expert_action(reverse_world);
                        const auto result = reverse_world.step(
                            reverse_action.drive, reverse_action.brake,
                            reverse_action.steering);
                        expert_trajectory.push_back({state, reverse_action.raw});
                        if (result.done)
                            break;
                    }
                    reverse_demo_success = reverse_world.success;
                    reverse_demo_steps = reverse_world.expert_reverse_steps;
                }
            }
            std::vector<Transition> trajectory;
            trajectory.reserve(max_episode_steps);
            {
                torch::NoGradGuard no_grad;
                for (int step = 0; step < max_episode_steps; ++step)
                {
                    if (is_training_cancel_requested(1))
                    {
                        optimize_pending_rollout();
                        save_training_state();
                        emit_log(callback, user_data,
                                 "중지 요청을 받아 현재 에피소드는 취소하고 완료한 에피소드의 학습 결과를 저장했습니다.");
                        return 2;
                    }
                    const auto state = world.observation();
                    const auto expert_action = navigation_expert_action(world);
                    expert_trajectory.push_back({state, expert_action.raw});
                    const auto action = blend_with_navigation_expert(
                        sample_action(policy, state), expert_action);
                    const auto result = world.step(action.drive, action.brake, action.steering);
                    trajectory.push_back(
                        {state, action.raw, action.log_probability, action.value, result.reward,
                         result.done});
                    if (result.done)
                        break;
                }
            }
            pending_rollout.insert(
                pending_rollout.end(),
                std::make_move_iterator(trajectory.begin()),
                std::make_move_iterator(trajectory.end()));
            pending_expert_examples.insert(
                pending_expert_examples.end(),
                std::make_move_iterator(expert_trajectory.begin()),
                std::make_move_iterator(expert_trajectory.end()));
            ++pending_rollout_episodes;
            ++history.episodes;
            ++history.stage_episodes[static_cast<size_t>(episode_stage)];
            history.successes += world.success ? 1U : 0U;
            history.stage_successes[static_cast<size_t>(episode_stage)] +=
                world.success ? 1U : 0U;
            ++progress.stage_episodes;
            recent_successes.push_back(world.success);
            if (recent_successes.size() > 100)
                recent_successes.pop_front();
            metrics << episode_number << ',' << episode_seed << ',' << episode_obstacle_count
                    << ',' << episode_goal_x << ',' << episode_goal_y << ',' << episode_mass
                    << ',' << episode_steering << ','
                    << (world.success ? 1 : 0) << ',' << world.steps << ',' << world.collisions
                    << ',' << world.cumulative_force_n << ',' << world.cumulative_impulse_ns
                    << ',' << episode_stage << ',' << (expert_success ? 1 : 0)
                    << ',' << (reverse_demo_success ? 1 : 0) << ',' << reverse_demo_steps
                    << '\n';
            if (!metrics)
                throw std::runtime_error("주행 학습 결과 CSV 쓰기에 실패했습니다.");

            if (episode_stage == fixed_task_stage && !fixed_task_challenge)
            {
                ++progress.curriculum_window_episodes;
                progress.curriculum_window_successes += world.success ? 1U : 0U;
                if (progress.curriculum_window_episodes == curriculum_window_size)
                {
                    const float success_rate =
                        static_cast<float>(progress.curriculum_window_successes) /
                        static_cast<float>(curriculum_window_size);
                    const float prior_difficulty = progress.curriculum_difficulty;
                    if (success_rate >= 0.5f)
                    {
                        progress.curriculum_difficulty =
                            std::min(1.0f, progress.curriculum_difficulty + 0.1f);
                    }
                    else if (success_rate < 0.35f)
                    {
                        progress.curriculum_difficulty =
                            std::max(0.05f, progress.curriculum_difficulty - 0.05f);
                    }
                    progress.curriculum_window_episodes = 0;
                    progress.curriculum_window_successes = 0;
                    std::ostringstream curriculum_message;
                    curriculum_message << "적응형 난이도 " << std::fixed
                                       << std::setprecision(2) << prior_difficulty << " → "
                                       << progress.curriculum_difficulty << " | 최근 50회 도착률 "
                                       << static_cast<int>(std::round(success_rate * 100.0f))
                                       << "%";
                    emit_log(callback, user_data, curriculum_message.str());
                    optimize_pending_rollout();
                    save_training_state();
                }
            }

            const bool checkpoint_due =
                episode % static_cast<int>(checkpoint_evaluation_interval) == 0 ||
                episode == episodes;
            const bool stage_evaluation_due =
                progress.stage_episodes % stage_evaluation_interval == 0 ||
                episode == episodes;
            if (pending_rollout_episodes >= ppo_rollout_episodes || checkpoint_due ||
                stage_evaluation_due)
                optimize_pending_rollout();

            if (checkpoint_due)
            {
                const auto current_evaluation =
                    evaluate_policy(policy, checkpoint_scenarios, physics);
                if (current_evaluation.cancelled)
                {
                    save_training_state();
                    emit_log(callback, user_data,
                             "평가 중 중지 요청을 받아 최신 학습 정책과 최고 정책을 보존했습니다.");
                    return 2;
                }
                const bool new_best = evaluation_is_better(current_evaluation, best_evaluation);
                if (new_best)
                {
                    best_evaluation = current_evaluation;
                    torch::serialize::OutputArchive archive;
                    policy->save(archive);
                    archive.save_to(best_model_path.string());
                }

                std::ostringstream evaluation_message;
                evaluation_message << "체크포인트 평가 " << episode_number << " | 기본 "
                                   << current_evaluation.successes << "/"
                                   << checkpoint_validation_scenarios << " | 후진 "
                                   << current_evaluation.reverse_successes << "/"
                                   << checkpoint_reverse_scenarios << " | 평균 목적지 거리 "
                                   << std::fixed << std::setprecision(1)
                                   << current_evaluation.average_goal_distance
                                   << "m | 최고 기본 " << best_evaluation.successes << "/"
                                   << checkpoint_validation_scenarios << " · 후진 "
                                   << best_evaluation.reverse_successes << "/"
                                   << checkpoint_reverse_scenarios;
                if (new_best)
                    evaluation_message << " | 최고 정책 별도 갱신";
                else
                    evaluation_message << " | 최신 학습 계속";
                emit_log(callback, user_data, evaluation_message.str());
            }

            if (progress.stage_episodes % stage_evaluation_interval == 0 ||
                episode == episodes)
            {
                const auto stage_scenarios = make_evaluation_scenarios(
                    progress.stage, stage_validation_scenarios,
                    0x6D2B79F5u + static_cast<uint32_t>(progress.stage),
                    goal_x, goal_y, obstacle_count);
                const auto stage_evaluation = evaluate_policy(
                    policy, stage_scenarios, physics);
                if (stage_evaluation.cancelled)
                {
                    save_training_state();
                    emit_log(callback, user_data,
                             "단계 평가 중 중지 요청을 받아 최신 학습 정책과 최고 정책을 보존했습니다.");
                    return 2;
                }
                const auto reverse_scenarios = make_reverse_scenarios(
                    reverse_validation_scenarios,
                    0xA11CE55u + static_cast<uint32_t>(progress.stage),
                    goal_x, goal_y, obstacle_count);
                const auto reverse_evaluation = evaluate_policy(
                    policy, reverse_scenarios, physics);
                if (reverse_evaluation.cancelled)
                {
                    save_training_state();
                    emit_log(callback, user_data,
                             "후진 기동 평가 중 중지 요청을 받아 최신 학습 정책과 최고 정책을 보존했습니다.");
                    return 2;
                }
                PolicyEvaluation baseline_evaluation = stage_evaluation;
                if (progress.stage != fixed_task_stage)
                {
                    const auto baseline_scenarios = make_evaluation_scenarios(
                        fixed_task_stage, stage_validation_scenarios, 0x4D595DF4u,
                        goal_x, goal_y, obstacle_count);
                    baseline_evaluation = evaluate_policy(
                        policy, baseline_scenarios, physics);
                    if (baseline_evaluation.cancelled)
                    {
                        save_training_state();
                        emit_log(callback, user_data,
                                 "기본 과제 평가 중 중지 요청을 받아 최신 학습 정책과 최고 정책을 보존했습니다.");
                        return 2;
                    }
                }

                const auto meets_threshold = [](uint32_t successes, size_t count, int percent)
                {
                    return count > 0 &&
                           static_cast<uint64_t>(successes) * 100 >= count * percent;
                };
                bool gate_passed = false;
                const bool reverse_gate_passed = meets_threshold(
                    reverse_evaluation.reverse_successes,
                    reverse_evaluation.reverse_scenarios, 80);
                if (progress.stage == fixed_task_stage)
                {
                    gate_passed = meets_threshold(
                                      stage_evaluation.successes, stage_scenarios.size(), 90) &&
                                  reverse_gate_passed;
                }
                else if (progress.stage == nearby_maps_stage)
                {
                    gate_passed =
                        meets_threshold(stage_evaluation.successes, stage_scenarios.size(), 85) &&
                        meets_threshold(
                            baseline_evaluation.successes, stage_validation_scenarios, 85) &&
                        reverse_gate_passed;
                }
                else
                {
                    gate_passed =
                        meets_threshold(stage_evaluation.successes, stage_scenarios.size(), 90) &&
                        meets_threshold(
                            baseline_evaluation.successes, stage_validation_scenarios, 85) &&
                        stage_evaluation.hard_scenarios > 0 &&
                        meets_threshold(
                            stage_evaluation.hard_successes,
                            stage_evaluation.hard_scenarios, 80) &&
                        reverse_gate_passed;
                }
                progress.passing_evaluations =
                    gate_passed ? progress.passing_evaluations + 1 : 0;
                std::ostringstream gate_message;
                gate_message << training_stage_name(progress.stage) << " 평가: "
                             << stage_evaluation.successes << "/"
                             << stage_scenarios.size() << " | 기본 과제 "
                             << baseline_evaluation.successes << "/"
                             << (progress.stage == fixed_task_stage
                                     ? stage_scenarios.size()
                                     : stage_validation_scenarios)
                             << " | 후진 " << reverse_evaluation.reverse_successes << "/"
                             << reverse_evaluation.reverse_scenarios
                             << " (80% 기준) | 연속 통과 "
                             << progress.passing_evaluations << "/2";
                if (progress.stage == diverse_maps_stage)
                    gate_message << " | 어려운 맵 " << stage_evaluation.hard_successes << "/"
                                 << stage_evaluation.hard_scenarios;
                emit_log(callback, user_data, gate_message.str());

                if (progress.passing_evaluations >= 2)
                {
                    if (progress.stage == diverse_maps_stage)
                    {
                        progress.stage = completed_training_stage;
                        progress.passing_evaluations = 0;
                        save_training_state();
                        emit_log(callback, user_data,
                                 "전체 맵 일반화 기준을 통과했습니다. 단계별 학습을 완료했습니다.");
                        break;
                    }

                    const int completed_stage = progress.stage;
                    ++progress.stage;
                    progress.stage_episodes = 0;
                    progress.passing_evaluations = 0;
                    recent_successes.clear();
                    progress.curriculum_difficulty = 0.05f;
                    progress.curriculum_window_episodes = 0;
                    progress.curriculum_window_successes = 0;
                    save_training_state();
                    std::ostringstream transition_message;
                    transition_message << training_stage_name(completed_stage)
                                       << " 기준 달성. 다음 단계로 진행: "
                                       << training_stage_name(progress.stage);
                    emit_log(callback, user_data, transition_message.str());
                }
            }

            if (checkpoint_due || stage_evaluation_due)
                save_training_state();

            if (episode % 10 == 0 || episode == episodes)
            {
                std::ostringstream progress_message;
                progress_message << "Episode " << history.episodes << "/" << total_episodes
                         << " | " << training_stage_name(episode_stage) << " 도착 "
                         << history.stage_successes[static_cast<size_t>(episode_stage)] << "/"
                         << history.stage_episodes[static_cast<size_t>(episode_stage)]
                         << " (" << std::fixed << std::setprecision(1)
                         << (history.stage_episodes[static_cast<size_t>(episode_stage)] == 0
                                 ? 0.0
                                 : 100.0 *
                                       history.stage_successes[static_cast<size_t>(episode_stage)] /
                                       history.stage_episodes[static_cast<size_t>(episode_stage)])
                         << "%)";
                const auto recent_success_count =
                    std::count(recent_successes.begin(), recent_successes.end(), true);
                progress_message << " | 최근 " << recent_successes.size() << "회 도착률 "
                         << recent_success_count << "/" << recent_successes.size() << " ("
                         << (recent_successes.empty()
                                 ? 0.0
                                 : 100.0 * recent_success_count / recent_successes.size())
                         << "%)"
                         << " | 이번 목표 (" << std::setprecision(1) << episode_goal_x << ", "
                         << episode_goal_y << ") · 장애물 " << episode_obstacle_count;
                emit_log(callback, user_data, progress_message.str());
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

DRIVING_EXPORT int run_driving_training(
    const char *output_directory, int episodes, int obstacle_count, uint32_t training_seed,
    float goal_x, float goal_y, float mass_kg, float steering_degrees, int resume,
    LogCallback callback, void *user_data, char *error_buffer, size_t error_capacity) noexcept
{
    const auto physics = physics_from_legacy(mass_kg, steering_degrees);
    return run_driving_training_with_physics(
        output_directory, episodes, obstacle_count, training_seed, goal_x, goal_y,
        &physics, resume, callback, user_data, error_buffer, error_capacity);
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

DRIVING_EXPORT int start_driving_simulation_with_physics(
    uint32_t seed, int obstacle_count, float goal_x, float goal_y,
    const VehiclePhysics *physics_ptr, DrivingSnapshot *snapshot,
    char *error_buffer, size_t error_capacity) noexcept
{
    try
    {
        if (!snapshot)
            throw std::invalid_argument("주행 시뮬레이션 결과 버퍼가 null입니다.");
        if (!physics_ptr)
            throw std::invalid_argument("차량 물성 설정이 null입니다.");
        const VehiclePhysics physics = *physics_ptr;
        validate_config(1, obstacle_count, goal_x, goal_y, physics);
        {
            std::lock_guard<std::mutex> lock(policy_mutex);
            if (!loaded_policy)
                throw std::runtime_error("먼저 주행 정책 모델을 학습하고 불러와야 합니다.");
        }
        auto world = std::make_unique<World>(
            seed, obstacle_count, goal_x, goal_y, physics, true);
        world->navigation_path = plan_navigation_path(*world);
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

DRIVING_EXPORT int start_driving_simulation(
    uint32_t seed, int obstacle_count, float goal_x, float goal_y,
    float mass_kg, float steering_degrees, DrivingSnapshot *snapshot,
    char *error_buffer, size_t error_capacity) noexcept
{
    const auto physics = physics_from_legacy(mass_kg, steering_degrees);
    return start_driving_simulation_with_physics(
        seed, obstacle_count, goal_x, goal_y, &physics, snapshot, error_buffer, error_capacity);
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
        const auto expert_action = navigation_expert_action(*active_world);
        const auto action = blend_with_navigation_expert(
            infer_action(loaded_policy, active_world->observation()), expert_action);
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
        active_world->navigation_path = plan_navigation_path(*active_world);
        active_world->navigation_cursor = 0;
        active_world->no_progress_steps = 0;
        active_world->expert_reverse_active = false;
        active_world->expert_reverse_maneuver_steps = 0;
        if (active_world->done)
        {
            active_world->done = false;
            active_world->success = false;
            active_world->steps = 0;
        }
        if (active_world->distance_to_goal() <= goal_radius_m &&
            active_world->speed_magnitude() <= goal_stop_speed_mps)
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
