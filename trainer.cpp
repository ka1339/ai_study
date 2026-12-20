#include <torch/torch.h>
#include <algorithm>
#include <cstring>
#include <iomanip>
#include <cstdlib>
#include <vector>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#define SPEED_TRAINER_EXPORT __declspec(dllexport)
#else
#define SPEED_TRAINER_EXPORT __attribute__((visibility("default")))
#endif

using TrainingLogCallback = void (*)(const char *, void *);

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
                              const std::vector<double> &accelerations)
{
    std::ofstream file(path);
    if (!file)
        throw std::runtime_error("Could not open output file: " + path.string());

    file << "time,target_speed,current_speed,accel\n";
    for (size_t i = 0; i < times.size(); ++i)
        file << times[i] << "," << target_speeds[i] << "," << current_speeds[i] << "," << accelerations[i] << "\n";

    if (!file)
        throw std::runtime_error("Could not write output file: " + path.string());
}

struct VehicleTensor
{
    torch::Tensor speed = torch::zeros({1});
    const float max_speed = 180.0f;
    const float air_resistance = 0.0001f;
    const float rolling_resistance = 0.01f;

    torch::Tensor update(torch::Tensor accel_input)
    {

        auto engine_force = accel_input * 0.02f;

        auto drag = (speed * rolling_resistance) + (speed * speed * air_resistance);

        auto acceleration = engine_force - drag;
        auto next_speed = speed + acceleration;

        next_speed = torch::clamp(next_speed, 0.0f, max_speed);
        speed = next_speed.detach();
        return next_speed;
    }

    void reset() { speed = torch::zeros({1}); }
};

struct SpeedController : torch::nn::Module
{
    SpeedController()
    {
        fc1 = register_module("fc1", torch::nn::Linear(2, 64));
        fc2 = register_module("fc2", torch::nn::Linear(64, 32));
        fc3 = register_module("fc3", torch::nn::Linear(32, 1));
    }

    torch::Tensor forward(torch::Tensor x)
    {
        x = torch::tanh(fc1->forward(x));
        x = torch::tanh(fc2->forward(x));

        return torch::sigmoid(fc3->forward(x)) * 100.0f;
    }

    torch::nn::Linear fc1{nullptr}, fc2{nullptr}, fc3{nullptr};
};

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

        auto model = std::make_shared<SpeedController>();

        torch::optim::Adam optimizer(model->parameters(), torch::optim::AdamOptions(0.002));

        VehicleTensor my_car;

        float first_target_speed = 0.0f;
        float last_target_speed = 0.0f;

        // Capture the first and last episodes for the Rust GUI.
        std::vector<double> t_first, x_target_first, x_current_first, x_accel_first;
        std::vector<double> t_last, x_target_last, x_current_last, x_accel_last;

        emit_log(log_callback, user_data, "--- AI Speed Control: Learning Smooth Throttle ---");

        for (int episode = 1; episode <= 150; ++episode)
        {
            float target_speed = (float)(rand() % 80 + 40);
            my_car.reset();

            for (int t = 0; t < 300; ++t)
            {
                optimizer.zero_grad();

                float current_s = my_car.speed.item<float>();

                auto state = torch::tensor({target_speed / 180.f, current_s / 180.f},
                                           torch::kFloat32)
                                 .view({1, 2});

                auto accel_output = model->forward(state);

                auto next_speed = my_car.update(accel_output);

                auto loss = torch::mse_loss(next_speed / 180.0f,
                                            torch::tensor({target_speed / 180.0f}));

                loss.backward();
                optimizer.step();

                if (episode == 1)
                {
                    if (t == 0) first_target_speed = target_speed;
                    t_first.push_back((double)t);
                    x_target_first.push_back((double)target_speed);
                    x_current_first.push_back((double)current_s);
                    x_accel_first.push_back((double)accel_output.item<float>());
                }

                if (episode == 150)
                {
                    if (t == 0) last_target_speed = target_speed;
                    t_last.push_back((double)t);
                    x_target_last.push_back((double)target_speed);
                    x_current_last.push_back((double)current_s);
                    x_accel_last.push_back((double)accel_output.item<float>());
                }

                if (episode % 20 == 0 && t % 100 == 0)
                {
                    std::ostringstream progress;
                    progress << "Ep: " << std::setw(3) << episode
                             << " | Step: " << std::setw(3) << t
                             << " | Tgt: " << std::setw(3) << (int)target_speed
                             << " | Spd: " << std::fixed << std::setprecision(1) << std::setw(5) << current_s
                             << " | Accel: " << std::setprecision(2) << std::setw(6)
                             << accel_output.item<float>() << "%";
                    emit_log(log_callback, user_data, progress.str());
                }
            }
        }

        std::filesystem::create_directories(output_path);
        write_episode_csv(output_path / "episode1.csv", t_first, x_target_first, x_current_first, x_accel_first);
        write_episode_csv(output_path / "episode150.csv", t_last, x_target_last, x_current_last, x_accel_last);

        std::ostringstream summary;
        summary << "--- Training Finished ---\n"
                << "First target speed: " << first_target_speed
                << " | Last target speed: " << last_target_speed;
        emit_log(log_callback, user_data, summary.str());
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