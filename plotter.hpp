#pragma once

#include <string>
#include <vector>

namespace svgplot {

enum class AxisSide { Left, Right };

struct Series {
    std::string name;
    std::vector<double> x;
    std::vector<double> y;
    std::string color = "#000";
    double strokeWidth = 2.0;
    AxisSide axis = AxisSide::Left;
    bool showPoints = false;
};

class Plotter {
public:
    Plotter(int width = 800, int height = 400);

    // Layout
    void setMargins(int left, int right, int top, int bottom);

    // Labels
    void setXLabel(const std::string& lab);
    void setY1Label(const std::string& lab);
    void setY2Label(const std::string& lab);
    // Title
    void setTitle(const std::string& lab);

    // Ranges (if autoScale==true, range will be computed from data)
    void setXRange(double min, double max, bool autoScale = true);
    void setY1Range(double min, double max, bool autoScale = true);
    void setY2Range(double min, double max, bool autoScale = true);

    // Data
    void addSeries(const Series& s);

    // Output
    std::string toSVG() const;
    bool saveToFile(const std::string& path) const;

private:
    // properties
    int width_, height_;
    int marginLeft_, marginRight_, marginTop_, marginBottom_;

    std::string xLabel_, y1Label_, y2Label_;
    std::string title_;

    bool xAuto_, y1Auto_, y2Auto_;
    double xMin_, xMax_, y1Min_, y1Max_, y2Min_, y2Max_;

    std::vector<Series> series_;

    // helpers
    static std::string escape(const std::string& s);
    static double niceStep(double span, int ticks);
};

} // namespace svgplot
