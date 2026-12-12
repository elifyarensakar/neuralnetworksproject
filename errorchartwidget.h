#ifndef ERRORCHARTWIDGET_H
#define ERRORCHARTWIDGET_H

#include <QWidget>
#include <vector>

class ErrorChartWidget : public QWidget {
    Q_OBJECT
public:
    explicit ErrorChartWidget(QWidget *parent = nullptr);
    void setErrors(const std::vector<double>& errors);
    void clear();

protected:
    void paintEvent(QPaintEvent *event) override;

private:
    std::vector<double> m_errors;
};

#endif // ERRORCHARTWIDGET_H
