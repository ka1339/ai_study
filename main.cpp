#include <torch/torch.h>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <vector>
#include <fstream>
#include <filesystem>
#include "Plotter.hpp"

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

int main()
{
    try
    {

        auto model = std::make_shared<SpeedController>();

        torch::optim::Adam optimizer(model->parameters(), torch::optim::AdamOptions(0.002));

        VehicleTensor my_car;

        float first_target_speed = 0.0f;
        float last_target_speed = 0.0f;

        // Data capture for plotting (first and last episode)
        std::vector<double> t_first, x_target_first, x_current_first, x_accel_first;
        std::vector<double> t_last, x_target_last, x_current_last, x_accel_last;

        std::cout << "--- AI Speed Control: Learning Smooth Throttle ---" << std::endl;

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
                    std::cout << "Ep: " << std::setw(3) << episode
                              << " | Step: " << std::setw(3) << t
                              << " | Tgt: " << std::setw(3) << (int)target_speed
                              << " | Spd: " << std::fixed << std::setprecision(1) << std::setw(5) << current_s
                              << " | Accel: " << std::setprecision(2) << std::setw(6)
                              << accel_output.item<float>() << "%" << std::endl;
                }
            }
        }

        // Create plots and CSVs for first and last episode
        {
            std::filesystem::create_directories("generated");

            // First episode plot
            svgplot::Plotter p1(900, 400);
            p1.setXLabel("Time step");
            p1.setY1Label("Speed (km/h)");
            p1.setY2Label("Accel (%)");
            p1.setXRange(0, 300, false);
            p1.setY1Range(0, 180, false);
            p1.setY2Range(0, 100, false);

            svgplot::Series s_tgt1;
            s_tgt1.name = "Target Speed";
            s_tgt1.x = t_first;
            s_tgt1.y = x_target_first;
            s_tgt1.color = "#d62728";
            s_tgt1.axis = svgplot::AxisSide::Left;

            svgplot::Series s_cur1;
            s_cur1.name = "Current Speed";
            s_cur1.x = t_first;
            s_cur1.y = x_current_first;
            s_cur1.color = "#1f77b4";
            s_cur1.axis = svgplot::AxisSide::Left;

            svgplot::Series s_acc1;
            s_acc1.name = "Accel Output";
            s_acc1.x = t_first;
            s_acc1.y = x_accel_first;
            s_acc1.color = "#2ca02c";
            s_acc1.axis = svgplot::AxisSide::Right;

            p1.addSeries(s_tgt1);
            p1.addSeries(s_cur1);
            p1.addSeries(s_acc1);
            {
                std::ostringstream ss;
                ss << "Episode 1 - Target " << (int)first_target_speed << " km/h";
                p1.setTitle(ss.str());
            }
            p1.saveToFile("generated/episode1.svg");

            // write CSV
            {
                std::ofstream f("generated/episode1.csv");
                f << "time,target_speed,current_speed,accel\n";
                for (size_t i = 0; i < t_first.size(); ++i)
                    f << t_first[i] << "," << x_target_first[i] << "," << x_current_first[i] << "," << x_accel_first[i] << "\n";
            }

            // Last episode plot
            svgplot::Plotter p2(900, 400);
            p2.setXLabel("Time step");
            p2.setY1Label("Speed (km/h)");
            p2.setY2Label("Accel (%)");
            p2.setXRange(0, 300, false);
            p2.setY1Range(0, 180, false);
            p2.setY2Range(0, 100, false);

            svgplot::Series s_tgt2;
            s_tgt2.name = "Target Speed";
            s_tgt2.x = t_last;
            s_tgt2.y = x_target_last;
            s_tgt2.color = "#d62728";
            s_tgt2.axis = svgplot::AxisSide::Left;

            svgplot::Series s_cur2;
            s_cur2.name = "Current Speed";
            s_cur2.x = t_last;
            s_cur2.y = x_current_last;
            s_cur2.color = "#1f77b4";
            s_cur2.axis = svgplot::AxisSide::Left;

            svgplot::Series s_acc2;
            s_acc2.name = "Accel Output";
            s_acc2.x = t_last;
            s_acc2.y = x_accel_last;
            s_acc2.color = "#2ca02c";
            s_acc2.axis = svgplot::AxisSide::Right;

            p2.addSeries(s_tgt2);
            p2.addSeries(s_cur2);
            p2.addSeries(s_acc2);
            {
                std::ostringstream ss;
                ss << "Episode 150 - Target " << (int)last_target_speed << " km/h";
                p2.setTitle(ss.str());
            }
            p2.saveToFile("generated/episode150.svg");

            // write CSV
            {
                std::ofstream f("generated/episode150.csv");
                f << "time,target_speed,current_speed,accel\n";
                for (size_t i = 0; i < t_last.size(); ++i)
                    f << t_last[i] << "," << x_target_last[i] << "," << x_current_last[i] << "," << x_accel_last[i] << "\n";
            }
        }

        std::cout << "--- Training Finished ---" << std::endl;
        std::cout << "First target speed: " << first_target_speed
                  << " | Last target speed: " << last_target_speed << std::endl;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Fatal Error: " << e.what() << std::endl;
    }

    std::cout << "\nPress Enter to exit...";
    std::cin.get();
    return 0;
}