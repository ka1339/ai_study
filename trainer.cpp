#include <torch/torch.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <cstdlib>
#include <vector>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <mutex>

#if defined(_WIN32)
#define SPEED_TRAINER_EXPORT __declspec(dllexport)
#else
#define SPEED_TRAINER_EXPORT __attribute__((visibility("default")))
#endif

using TrainingLogCallback = void (*)(const char *, void *);

static std::array<std::atomic<bool>, 2> training_cancel_flags{};

extern "C" SPEED_TRAINER_EXPORT int set_training_cancel(
    int training_kind, int cancelled) noexcept
{
    if (training_kind < 0 || training_kind >= static_cast<int>(training_cancel_flags.size()) ||
        (cancelled != 0 && cancelled != 1))
        return 1;
    training_cancel_flags[static_cast<size_t>(training_kind)].store(
        cancelled != 0, std::memory_order_release);
    return 0;
}

extern "C" SPEED_TRAINER_EXPORT int is_training_cancel_requested(int training_kind) noexcept
{
    if (training_kind < 0 || training_kind >= static_cast<int>(training_cancel_flags.size()))
        return 0;
    return training_cancel_flags[static_cast<size_t>(training_kind)].load(
               std::memory_order_acquire)
               ? 1
               : 0;
}

static void emit_log(TrainingLogCallback callback, void *user_data, const std::string &message)
{
    if (callback)
        callback(message.c_str(), user_data);
}

static void set_error_message(char *buffer, size_t capacity, const char *message) noexcept
{
    if (!buffer || capacity == 0)
        return;

    const size_t length = std::min(capacity - 1, std::strlen(message));
    std::memcpy(buffer, message, length);
    buffer[length] = '\0';
}

static void write_episode_csv(const std::filesystem::path &path,
                              const std::vector<double> &times,
                              const std::vector<double> &target_speeds,
                              const std::vector<double> &current_speeds,
                              const std::vector<double> &throttles,
                              const std::vector<double> &brakes)
{
    std::ofstream file(path);
    if (!file)
        throw std::runtime_error("Could not open output file: " + path.string());

    file << "time,target_speed,current_speed,throttle,brake\n";
    for (size_t i = 0; i < times.size(); ++i)
        file << times[i] << "," << target_speeds[i] << "," << current_speeds[i]
             << "," << throttles[i] << "," << brakes[i] << "\n";

    if (!file)
        throw std::runtime_error("Could not write output file: " + path.string());
}

struct VehicleProfile
{
    const char *name;
    const char *model_key;
    const char *result_filename;
    float max_speed;
    float engine_force;
    float brake_force;
    float rolling_resistance;
    float air_resistance;
};

static constexpr std::array<VehicleProfile, 3> vehicle_profiles{{
    {"경차", "compact", "compact_episode300.csv", 150.0f, 0.025f, 0.045f, 0.010f, 0.00008f},
    {"트럭", "truck", "truck_episode300.csv", 130.0f, 0.030f, 0.060f, 0.016f, 0.00006f},
    {"스포츠카", "sports", "sports_episode300.csv", 240.0f, 0.045f, 0.075f, 0.008f, 0.000035f},
}};

static constexpr size_t training_stages = 4;
static constexpr size_t trained_model_count = vehicle_profiles.size() * training_stages;

struct VehicleTensor
{
    explicit VehicleTensor(const VehicleProfile &vehicle)
        : profile(vehicle), speed(torch::zeros({1}))
    {
    }

    const VehicleProfile &profile;
    torch::Tensor speed;

    torch::Tensor update(torch::Tensor throttle_input, torch::Tensor brake_input)
    {
        auto engine_force = throttle_input * (1.0f - brake_input / 100.0f) *
                            profile.engine_force;
        auto brake_force = brake_input * profile.brake_force;

        auto drag = (speed * profile.rolling_resistance) +
                    (speed * speed * profile.air_resistance);

        auto acceleration = engine_force - brake_force - drag;
        auto unconstrained_speed = speed + acceleration;
        speed = torch::clamp(unconstrained_speed, 0.0f, profile.max_speed).detach();
        return unconstrained_speed;
    }

    void reset() { speed = torch::zeros({1}); }
};

struct SpeedController : torch::nn::Module
{
    SpeedController()
    {
        fc1 = register_module("fc1", torch::nn::Linear(2, 64));
        fc2 = register_module("fc2", torch::nn::Linear(64, 32));
        fc3 = register_module("fc3", torch::nn::Linear(32, 2));
    }

    torch::Tensor forward(torch::Tensor x)
    {
        x = torch::tanh(fc1->forward(x));
        x = torch::tanh(fc2->forward(x));

        return torch::sigmoid(fc3->forward(x)) * 100.0f;
    }

    torch::nn::Linear fc1{nullptr}, fc2{nullptr}, fc3{nullptr};
};

static std::mutex saved_models_mutex;
static std::array<std::shared_ptr<SpeedController>, trained_model_count> saved_models;

static void save_model(const std::shared_ptr<SpeedController> &model, const std::filesystem::path &path)
{
    torch::serialize::OutputArchive archive;
    model->save(archive);
    archive.save_to(path.string());
}

static std::shared_ptr<SpeedController> load_model(const std::filesystem::path &path)
{
    auto model = std::make_shared<SpeedController>();
    torch::serialize::InputArchive archive;
    archive.load_from(path.string());
    model->load(archive);
    model->eval();
    return model;
}

extern "C" SPEED_TRAINER_EXPORT int run_training(
    const char *output_directory,
    TrainingLogCallback log_callback,
    void *user_data,
    char *error_buffer,
    size_t error_capacity) noexcept
{
    try
    {
        if (!output_directory)
            throw std::invalid_argument("Output directory is null.");

        const auto output_path = std::filesystem::u8path(output_directory);
        std::filesystem::create_directories(output_path);

        for (const auto &profile : vehicle_profiles)
        {
            auto model = std::make_shared<SpeedController>();
            torch::optim::Adam optimizer(model->parameters(), torch::optim::AdamOptions(0.002));
            VehicleTensor car(profile);
            std::vector<double> times, target_speeds, current_speeds, throttles, brakes;
            std::ostringstream start_message;
            start_message << "--- " << profile.name << " 차량 학습 시작 ---";
            emit_log(log_callback, user_data, start_message.str());

            for (int episode = 1; episode <= 300; ++episode)
            {
                if (is_training_cancel_requested(0))
                {
                    emit_log(log_callback, user_data, "학습 중지 요청을 확인했습니다.");
                    return 2;
                }
                const int target_range = static_cast<int>(profile.max_speed * 0.8f) - 39;
                const float target_a = static_cast<float>(rand() % target_range + 40);
                const float target_b = static_cast<float>(rand() % target_range + 40);
                const float first_target = episode % 2 == 1
                                               ? std::max(target_a, target_b)
                                               : std::min(target_a, target_b);
                const float second_target = episode % 2 == 1
                                                ? std::min(target_a, target_b)
                                                : std::max(target_a, target_b);
                car.reset();

                for (int t = 0; t < 300; ++t)
                {
                    if (is_training_cancel_requested(0))
                    {
                        emit_log(log_callback, user_data, "학습 중지 요청을 확인했습니다.");
                        return 2;
                    }
                    optimizer.zero_grad();

                    const float target_speed = t < 150 ? first_target : second_target;
                    const float current_speed = car.speed.item<float>();
                    auto state = torch::tensor(
                                     {target_speed / profile.max_speed,
                                      current_speed / profile.max_speed},
                                     torch::kFloat32)
                                     .view({1, 2});

                    auto controls = model->forward(state);
                    auto throttle = controls[0][0];
                    auto brake = controls[0][1];
                    auto next_speed = car.update(throttle, brake);
                    auto normalized_target = torch::tensor(
                        {target_speed / profile.max_speed}, torch::kFloat32);
                    auto speed_loss =
                        torch::mse_loss(next_speed / profile.max_speed, normalized_target);
                    auto control_overlap = throttle * brake / 10000.0f;
                    auto loss = speed_loss + control_overlap * 0.02f;
                    loss.backward();
                    optimizer.step();

                    if (episode == 300)
                    {
                        times.push_back(static_cast<double>(t));
                        target_speeds.push_back(static_cast<double>(target_speed));
                        current_speeds.push_back(static_cast<double>(current_speed));
                        throttles.push_back(static_cast<double>(throttle.item<float>()));
                        brakes.push_back(static_cast<double>(brake.item<float>()));
                    }

                    if (episode % 20 == 0 && t % 100 == 0)
                    {
                        std::ostringstream progress;
                        progress << profile.name << " | Ep: " << std::setw(3) << episode
                                 << " | Step: " << std::setw(3) << t
                                 << " | Tgt: " << std::setw(3) << (int)target_speed
                                 << " | Spd: " << std::fixed << std::setprecision(1)
                                 << std::setw(5) << current_speed
                                 << " | Throttle: " << std::setprecision(1)
                                 << throttle.item<float>() << "%"
                                 << " | Brake: " << brake.item<float>() << "%";
                        emit_log(log_callback, user_data, progress.str());
                    }
                }

                if (episode % 75 == 0)
                {
                    const auto model_filename =
                        std::string("model_") + profile.model_key + "_brake_v2_episode" +
                        std::to_string(episode) + ".pt";
                    save_model(model, output_path / model_filename);
                    std::ostringstream checkpoint_message;
                    checkpoint_message << profile.name << " " << episode
                                       << "회차 체크포인트 저장 완료";
                    emit_log(log_callback, user_data, checkpoint_message.str());
                }
            }

            write_episode_csv(output_path / profile.result_filename,
                              times, target_speeds, current_speeds, throttles, brakes);
            std::ostringstream saved_message;
            saved_message << profile.name << " 모델 및 300회차 학습 결과 저장 완료";
            emit_log(log_callback, user_data, saved_message.str());
        }

        emit_log(log_callback, user_data, "--- All three vehicle models trained ---");
        return 0;
    }
    catch (const std::exception &e)
    {
        set_error_message(error_buffer, error_capacity, e.what());
        return 1;
    }
    catch (...)
    {
        set_error_message(error_buffer, error_capacity, "Unknown C++ training error.");
        return 1;
    }
}

extern "C" SPEED_TRAINER_EXPORT int load_saved_models(
    const char *const *model_paths,
    size_t model_count,
    char *error_buffer,
    size_t error_capacity) noexcept
{
    try
    {
        if (!model_paths || model_count != trained_model_count)
            throw std::invalid_argument("Loading requires all vehicle-stage model paths.");

        std::array<std::shared_ptr<SpeedController>, trained_model_count> loaded_models;
        for (size_t index = 0; index < trained_model_count; ++index)
        {
            if (!model_paths[index])
                throw std::invalid_argument("Model path is null.");
            loaded_models[index] = load_model(std::filesystem::u8path(model_paths[index]));
        }
        {
            std::lock_guard<std::mutex> lock(saved_models_mutex);
            saved_models = std::move(loaded_models);
        }
        return 0;
    }
    catch (const std::exception &e)
    {
        set_error_message(error_buffer, error_capacity, e.what());
        return 1;
    }
    catch (...)
    {
        set_error_message(error_buffer, error_capacity, "Unknown model loading error.");
        return 1;
    }
}

extern "C" SPEED_TRAINER_EXPORT int run_saved_models_step(
    float target_speed,
    float *current_speeds,
    float *throttle_inputs,
    float *brake_inputs,
    size_t model_count,
    char *error_buffer,
    size_t error_capacity) noexcept
{
    try
    {
        if (!std::isfinite(target_speed) || target_speed < 0.0f || target_speed > 240.0f)
            throw std::invalid_argument("Target speed must be between 0 and 240 km/h.");
        if (!current_speeds || !throttle_inputs || !brake_inputs ||
            model_count != trained_model_count)
            throw std::invalid_argument("Live inference requires all vehicle-stage model buffers.");

        std::array<std::shared_ptr<SpeedController>, trained_model_count> models;
        {
            std::lock_guard<std::mutex> lock(saved_models_mutex);
            models = saved_models;
        }

        torch::NoGradGuard no_grad;
        for (size_t index = 0; index < models.size(); ++index)
        {
            if (!models[index])
                throw std::runtime_error("Saved models have not been loaded.");
            const auto vehicle_index = index / training_stages;
            const auto &profile = vehicle_profiles[vehicle_index];
            if (!std::isfinite(current_speeds[index]) || current_speeds[index] < 0.0f ||
                current_speeds[index] > profile.max_speed)
                throw std::invalid_argument("Current speed is outside the vehicle's speed range.");

            auto state = torch::tensor(
                             {target_speed / profile.max_speed,
                              current_speeds[index] / profile.max_speed},
                             torch::kFloat32)
                             .view({1, 2});
            auto controls = models[index]->forward(state);
            auto throttle = controls[0][0];
            auto brake = controls[0][1];
            VehicleTensor car(profile);
            car.speed = torch::tensor({current_speeds[index]}, torch::kFloat32);
            auto next_speed = car.update(throttle, brake);
            current_speeds[index] =
                torch::clamp(next_speed, 0.0f, profile.max_speed).item<float>();
            throttle_inputs[index] = throttle.item<float>();
            brake_inputs[index] = brake.item<float>();
        }
        return 0;
    }
    catch (const std::exception &e)
    {
        set_error_message(error_buffer, error_capacity, e.what());
        return 1;
    }
    catch (...)
    {
        set_error_message(error_buffer, error_capacity, "Unknown inference error.");
        return 1;
    }
}