#include <torch/torch.h>
#include <algorithm>
#include <array>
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

static std::mutex saved_models_mutex;
static std::shared_ptr<SpeedController> model_25;
static std::shared_ptr<SpeedController> model_75;
static std::shared_ptr<SpeedController> model_150;
static std::shared_ptr<SpeedController> model_300;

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

        auto model = std::make_shared<SpeedController>();

        torch::optim::Adam optimizer(model->parameters(), torch::optim::AdamOptions(0.002));

        VehicleTensor my_car;

        float target_speed_25 = 0.0f;
        float target_speed_300 = 0.0f;

        // Capture the selected training episodes for the Rust GUI.
        std::vector<double> t_25, x_target_25, x_current_25, x_accel_25;
        std::vector<double> t_300, x_target_300, x_current_300, x_accel_300;

        emit_log(log_callback, user_data, "--- AI Speed Control: Learning Smooth Throttle ---");

        for (int episode = 1; episode <= 300; ++episode)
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

                if (episode == 25)
                {
                    if (t == 0) target_speed_25 = target_speed;
                    t_25.push_back((double)t);
                    x_target_25.push_back((double)target_speed);
                    x_current_25.push_back((double)current_s);
                    x_accel_25.push_back((double)accel_output.item<float>());
                }

                if (episode == 300)
                {
                    if (t == 0) target_speed_300 = target_speed;
                    t_300.push_back((double)t);
                    x_target_300.push_back((double)target_speed);
                    x_current_300.push_back((double)current_s);
                    x_accel_300.push_back((double)accel_output.item<float>());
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

            if (episode == 25)
            {
                save_model(model, output_path / "model_episode25.pt");
                emit_log(log_callback, user_data, "Episode 25 모델 저장 완료");
            }
            if (episode == 75)
            {
                save_model(model, output_path / "model_episode75.pt");
                emit_log(log_callback, user_data, "Episode 75 모델 저장 완료");
            }
            if (episode == 150)
            {
                save_model(model, output_path / "model_episode150.pt");
                emit_log(log_callback, user_data, "Episode 150 모델 저장 완료");
            }
            if (episode == 300)
            {
                save_model(model, output_path / "model_episode300.pt");
                emit_log(log_callback, user_data, "Episode 300 모델 저장 완료");
            }
        }

        write_episode_csv(output_path / "episode25.csv", t_25, x_target_25, x_current_25, x_accel_25);
        write_episode_csv(output_path / "episode300.csv", t_300, x_target_300, x_current_300, x_accel_300);

        std::ostringstream summary;
        summary << "--- Training Finished ---\n"
                << "Episode 25 target speed: " << target_speed_25
                << " | Episode 300 target speed: " << target_speed_300;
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

extern "C" SPEED_TRAINER_EXPORT int load_saved_models(
    const char *model_25_path,
    const char *model_75_path,
    const char *model_150_path,
    const char *model_300_path,
    char *error_buffer,
    size_t error_capacity) noexcept
{
    try
    {
        if (!model_25_path || !model_75_path || !model_150_path || !model_300_path)
            throw std::invalid_argument("Model path is null.");

        auto loaded_25 = load_model(std::filesystem::u8path(model_25_path));
        auto loaded_75 = load_model(std::filesystem::u8path(model_75_path));
        auto loaded_150 = load_model(std::filesystem::u8path(model_150_path));
        auto loaded_300 = load_model(std::filesystem::u8path(model_300_path));
        {
            std::lock_guard<std::mutex> lock(saved_models_mutex);
            model_25 = std::move(loaded_25);
            model_75 = std::move(loaded_75);
            model_150 = std::move(loaded_150);
            model_300 = std::move(loaded_300);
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
    float *accelerations,
    size_t model_count,
    char *error_buffer,
    size_t error_capacity) noexcept
{
    try
    {
        if (!std::isfinite(target_speed) || target_speed < 0.0f || target_speed > 180.0f)
            throw std::invalid_argument("Target speed must be between 0 and 180 km/h.");
        if (!current_speeds || !accelerations || model_count != 4)
            throw std::invalid_argument("Live inference requires four model buffers.");

        std::array<std::shared_ptr<SpeedController>, 4> models;
        {
            std::lock_guard<std::mutex> lock(saved_models_mutex);
            models = {model_25, model_75, model_150, model_300};
        }

        torch::NoGradGuard no_grad;
        const auto normalized_target = target_speed / 180.0f;
        for (size_t index = 0; index < models.size(); ++index)
        {
            if (!models[index])
                throw std::runtime_error("Saved models have not been loaded.");
            if (!std::isfinite(current_speeds[index]) || current_speeds[index] < 0.0f || current_speeds[index] > 180.0f)
                throw std::invalid_argument("Current speed must be between 0 and 180 km/h.");

            auto state = torch::tensor(
                             {normalized_target, current_speeds[index] / 180.0f},
                             torch::kFloat32)
                             .view({1, 2});
            auto acceleration = models[index]->forward(state);
            VehicleTensor car;
            car.speed = torch::tensor({current_speeds[index]}, torch::kFloat32);
            auto next_speed = car.update(acceleration);
            current_speeds[index] = next_speed.item<float>();
            accelerations[index] = acceleration.item<float>();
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