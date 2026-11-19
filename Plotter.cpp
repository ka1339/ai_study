#include "Plotter.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <fstream>

using namespace std;

namespace svgplot
{

    static double clamp(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }

    Plotter::Plotter(int width, int height)
        : width_(width), height_(height),
          marginLeft_(60), marginRight_(60), marginTop_(20), marginBottom_(60),
          xAuto_(true), y1Auto_(true), y2Auto_(true),
          xMin_(0), xMax_(1), y1Min_(0), y1Max_(1), y2Min_(0), y2Max_(1) {}

    void Plotter::setMargins(int left, int right, int top, int bottom)
    {
        marginLeft_ = left;
        marginRight_ = right;
        marginTop_ = top;
        marginBottom_ = bottom;
    }

    void Plotter::setXLabel(const std::string &lab) { xLabel_ = lab; }
    void Plotter::setY1Label(const std::string &lab) { y1Label_ = lab; }
    void Plotter::setY2Label(const std::string &lab) { y2Label_ = lab; }
    void Plotter::setTitle(const std::string &lab) { title_ = lab; }

    void Plotter::setXRange(double min, double max, bool autoScale)
    {
        xMin_ = min;
        xMax_ = max;
        xAuto_ = autoScale;
    }
    void Plotter::setY1Range(double min, double max, bool autoScale)
    {
        y1Min_ = min;
        y1Max_ = max;
        y1Auto_ = autoScale;
    }
    void Plotter::setY2Range(double min, double max, bool autoScale)
    {
        y2Min_ = min;
        y2Max_ = max;
        y2Auto_ = autoScale;
    }

    void Plotter::addSeries(const Series &s) { series_.push_back(s); }

    string Plotter::escape(const std::string &s)
    {
        string out;
        out.reserve(s.size());
        for (char c : s)
        {
            if (c == '&')
                out += "&amp;";
            else if (c == '<')
                out += "&lt;";
            else if (c == '>')
                out += "&gt;";
            else if (c == '"')
                out += "&quot;";
            else
                out.push_back(c);
        }
        return out;
    }

    // nice step algorithm: chooses round step near span/ticks
    double Plotter::niceStep(double span, int ticks)
    {
        if (span <= 0 || ticks <= 0)
            return 1.0;
        double raw = span / ticks;
        double exp = floor(log10(raw));
        double base = pow(10.0, exp);
        double r = raw / base;
        double nice;
        if (r <= 1.5)
            nice = 1.0;
        else if (r <= 3.0)
            nice = 2.0;
        else if (r <= 7.0)
            nice = 5.0;
        else
            nice = 10.0;
        return nice * base;
    }

    string Plotter::toSVG() const
    {
        // compute autos
        double xmin = xMin_, xmax = xMax_, y1min = y1Min_, y1max = y1Max_, y2min = y2Min_, y2max = y2Max_;
        bool hasX = false, hasY1 = false, hasY2 = false;
        for (auto &s : series_)
        {
            if (s.x.empty() || s.y.empty())
                continue;
            for (size_t i = 0; i < s.x.size() && i < s.y.size(); ++i)
            {
                double xv = s.x[i];
                double yv = s.y[i];
                if (!hasX)
                {
                    xmin = xv;
                    xmax = xv;
                    hasX = true;
                }
                else
                {
                    xmin = min(xmin, xv);
                    xmax = max(xmax, xv);
                }
                if (s.axis == AxisSide::Left)
                {
                    if (!hasY1)
                    {
                        y1min = yv;
                        y1max = yv;
                        hasY1 = true;
                    }
                    else
                    {
                        y1min = min(y1min, yv);
                        y1max = max(y1max, yv);
                    }
                }
                else
                {
                    if (!hasY2)
                    {
                        y2min = yv;
                        y2max = yv;
                        hasY2 = true;
                    }
                    else
                    {
                        y2min = min(y2min, yv);
                        y2max = max(y2max, yv);
                    }
                }
            }
        }
        if (xAuto_ && hasX)
        {
            if (xmin == xmax)
            {
                xmin -= 0.5;
                xmax += 0.5;
            }
        }
        else
        {
            hasX = true;
        }
        if (y1Auto_ && hasY1)
        {
            if (y1min == y1max)
            {
                y1min -= 0.5;
                y1max += 0.5;
            }
        }
        else
        {
            hasY1 = hasY1 || true;
        }
        if (y2Auto_ && hasY2)
        {
            if (y2min == y2max)
            {
                y2min -= 0.5;
                y2max += 0.5;
            }
        }
        else
        {
            hasY2 = hasY2 || true;
        }

        if (!hasX)
        {
            xmin = 0;
            xmax = 1;
        }
        if (!hasY1)
        {
            y1min = 0;
            y1max = 1;
        }
        if (!hasY2)
        {
            y2min = 0;
            y2max = 1;
        }

        // if autoscale requested, use computed ranges
        double XMIN = xAuto_ ? xmin : xMin_;
        double XMAX = xAuto_ ? xmax : xMax_;
        double Y1MIN = y1Auto_ ? y1min : y1Min_;
        double Y1MAX = y1Auto_ ? y1max : y1Max_;
        double Y2MIN = y2Auto_ ? y2min : y2Min_;
        double Y2MAX = y2Auto_ ? y2max : y2Max_;

        // nice ticks
        int yTicks = 5;
        int xTicks = 6;
        double xSpan = XMAX - XMIN;
        double y1Span = Y1MAX - Y1MIN;
        double y2Span = Y2MAX - Y2MIN;
        double xStep = niceStep(xSpan, xTicks);
        double y1Step = niceStep(y1Span, yTicks);
        double y2Step = niceStep(y2Span, yTicks);

        double xStart = floor(XMIN / xStep) * xStep;
        double y1Start = floor(Y1MIN / y1Step) * y1Step;
        double y2Start = floor(Y2MIN / y2Step) * y2Step;

        int plotLeft = marginLeft_;
        int plotRight = width_ - marginRight_;
        int plotTop = marginTop_;
        int plotBottom = height_ - marginBottom_;
        int plotW = plotRight - plotLeft;
        int plotH = plotBottom - plotTop;

        auto xToPx = [&](double xv) -> double
        {
            if (XMAX - XMIN == 0)
                return plotLeft + plotW / 2.0;
            return plotLeft + (xv - XMIN) / (XMAX - XMIN) * plotW;
        };
        auto y1ToPx = [&](double yv) -> double
        {
            if (Y1MAX - Y1MIN == 0)
                return plotTop + plotH / 2.0;
            return plotBottom - (yv - Y1MIN) / (Y1MAX - Y1MIN) * plotH;
        };
        auto y2ToPx = [&](double yv) -> double
        {
            if (Y2MAX - Y2MIN == 0)
                return plotTop + plotH / 2.0;
            return plotBottom - (yv - Y2MIN) / (Y2MAX - Y2MIN) * plotH;
        };

        ostringstream out;
        out << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
        out << "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 " << width_ << " " << height_ << "\" width=\"" << width_ << "\">\n";

        // background grid
        out << "  <rect x=\"0\" y=\"0\" width=\"" << width_ << "\" height=\"" << height_ << "\" fill=\"#fff\"/>\n";

        // draw horizontal grid lines for y1 ticks
        out << "  <g stroke=\"#eee\" stroke-width=\"1\">\n";
        for (double yt = y1Start; yt <= Y1MAX + 1e-9; yt += y1Step)
        {
            double py = y1ToPx(yt);
            out << "    <line x1=\"" << plotLeft << "\" y1=\"" << py << "\" x2=\"" << plotRight << "\" y2=\"" << py << "\" />\n";
        }
        out << "  </g>\n";

        // axes
        out << "  <g stroke=\"#000\" stroke-width=\"1\" fill=\"#000\">\n";
        // X axis
        out << "    <line x1=\"" << plotLeft << "\" y1=\"" << plotBottom << "\" x2=\"" << plotRight << "\" y2=\"" << plotBottom << "\" />\n";
        // Y1 axis (left)
        out << "    <line x1=\"" << plotLeft << "\" y1=\"" << plotTop << "\" x2=\"" << plotLeft << "\" y2=\"" << plotBottom << "\" />\n";
        // Y2 axis (right)
        out << "    <line x1=\"" << plotRight << "\" y1=\"" << plotTop << "\" x2=\"" << plotRight << "\" y2=\"" << plotBottom << "\" />\n";
        out << "  </g>\n";

        // X ticks and labels
        out << "  <g font-family=\"Arial\" font-size=\"12\" fill=\"#333\">\n";
        for (double xt = xStart; xt <= XMAX + 1e-9; xt += xStep)
        {
            double px = xToPx(xt);
            out << "    <line x1=\"" << px << "\" y1=\"" << plotBottom << "\" x2=\"" << px << "\" y2=\"" << plotBottom + 6 << "\" stroke=\"#000\" stroke-width=\"1\" />\n";
            ostringstream label;
            label << fixed << setprecision((xStep < 1.0) ? 2 : 0) << xt;
            out << "    <text x=\"" << px << "\" y=\"" << plotBottom + 20 << "\" text-anchor=\"middle\">" << escape(label.str()) << "</text>\n";
        }
        out << "  </g>\n";

        // Y1 ticks/labels (left)
        out << "  <g font-family=\"Arial\" font-size=\"12\" fill=\"#333\">\n";
        for (double yt = y1Start; yt <= Y1MAX + 1e-9; yt += y1Step)
        {
            double py = y1ToPx(yt);
            out << "    <line x1=\"" << plotLeft - 6 << "\" y1=\"" << py << "\" x2=\"" << plotLeft << "\" y2=\"" << py << "\" stroke=\"#000\" stroke-width=\"1\" />\n";
            ostringstream label;
            label << fixed << setprecision((y1Step < 1.0) ? 2 : 0) << yt;
            out << "    <text x=\"" << plotLeft - 8 << "\" y=\"" << py + 4 << "\" text-anchor=\"end\">" << escape(label.str()) << "</text>\n";
        }
        out << "  </g>\n";

        // Y2 ticks/labels (right)
        out << "  <g font-family=\"Arial\" font-size=\"12\" fill=\"#333\">\n";
        for (double yt = y2Start; yt <= Y2MAX + 1e-9; yt += y2Step)
        {
            double py = y2ToPx(yt);
            out << "    <line x1=\"" << plotRight << "\" y1=\"" << py << "\" x2=\"" << plotRight + 6 << "\" y2=\"" << py << "\" stroke=\"#000\" stroke-width=\"1\" />\n";
            ostringstream label;
            label << fixed << setprecision((y2Step < 1.0) ? 2 : 0) << yt;
            out << "    <text x=\"" << plotRight + 8 << "\" y=\"" << py + 4 << "\" text-anchor=\"start\">" << escape(label.str()) << "</text>\n";
        }
        out << "  </g>\n";

        // Axis labels
        if (!xLabel_.empty())
            out << "  <text x=\"" << (plotLeft + plotRight) / 2.0 << "\" y=\"" << height_ - 10 << "\" text-anchor=\"middle\" font-family=\"Arial\" font-size=\"14\" fill=\"#000\">" << escape(xLabel_) << "</text>\n";
        if (!y1Label_.empty())
            out << "  <text x=\"" << 20 << "\" y=\"" << (plotTop + plotBottom) / 2.0 << "\" transform=\"rotate(-90 20," << (plotTop + plotBottom) / 2.0 << ")\" text-anchor=\"middle\" font-family=\"Arial\" font-size=\"14\" fill=\"#000\">" << escape(y1Label_) << "</text>\n";
        if (!y2Label_.empty())
            out << "  <text x=\"" << width_ - 20 << "\" y=\"" << (plotTop + plotBottom) / 2.0 << "\" transform=\"rotate(90 " << width_ - 20 << "," << (plotTop + plotBottom) / 2.0 << ")\" text-anchor=\"middle\" font-family=\"Arial\" font-size=\"14\" fill=\"#000\">" << escape(y2Label_) << "</text>\n";

        // Title (centered above plot area, inside top margin)
        if (!title_.empty())
        {
            // place the title inside the top margin area (above the plot)
            double titleY = std::max(12.0, marginTop_ / 2.0 + 6.0);
            out << "  <text x=\"" << (width_ / 2.0) << "\" y=\"" << titleY << "\" text-anchor=\"middle\" font-family=\"Arial\" font-size=\"16\" font-weight=\"bold\" fill=\"#000\">" << escape(title_) << "</text>\n";
        }

        // Draw series
        for (auto &s : series_)
        {
            if (s.x.empty() || s.y.empty())
                continue;
            ostringstream path;
            path << "M ";
            bool started = false;
            for (size_t i = 0; i < s.x.size() && i < s.y.size(); ++i)
            {
                double px = xToPx(s.x[i]);
                double py = (s.axis == AxisSide::Left) ? y1ToPx(s.y[i]) : y2ToPx(s.y[i]);
                if (!started)
                {
                    path << px << " " << py;
                    started = true;
                }
                else
                    path << " L " << px << " " << py;
            }
            out << "  <path d=\"" << path.str() << "\" fill=\"none\" stroke=\"" << s.color << "\" stroke-width=\"" << s.strokeWidth << "\" />\n";
            if (s.showPoints)
            {
                for (size_t i = 0; i < s.x.size() && i < s.y.size(); ++i)
                {
                    double px = xToPx(s.x[i]);
                    double py = (s.axis == AxisSide::Left) ? y1ToPx(s.y[i]) : y2ToPx(s.y[i]);
                    out << "  <circle cx=\"" << px << "\" cy=\"" << py << "\" r=\"3\" fill=\"" << s.color << "\" />\n";
                }
            }
        }

        // Legend
        if (!series_.empty())
        {
            int lx = plotRight - 120;
            int ly = plotTop + 10;
            int lh = 18;
            int idx = 0;
            out << "  <g font-family=\"Arial\" font-size=\"12\">\n";
            for (auto &s : series_)
            {
                out << "    <rect x=\"" << lx << "\" y=\"" << ly + idx * (lh + 4) << "\" width=\"16\" height=\"10\" fill=\"" << s.color << "\" />\n";
                out << "    <text x=\"" << lx + 20 << "\" y=\"" << ly + idx * (lh + 4) + 9 << "\" text-anchor=\"start\">" << escape(s.name) << "</text>\n";
                ++idx;
            }
            out << "  </g>\n";
        }

        out << "</svg>\n";
        return out.str();
    }

    // HTML/blogger helper functions removed. Use `toSVG()` and `saveToFile()`.

    bool Plotter::saveToFile(const std::string &path) const
    {
        ofstream f(path, ios::binary);
        if (!f)
            return false;
        f << toSVG();
        return true;
    }

} // namespace svgplot
