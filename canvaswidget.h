#ifndef CANVASWIDGET_H
#define CANVASWIDGET_H

#include <QWidget>
#include <vector>


struct Sample {
    double x1;
    double x2;
    int label; // Sınıf numarası (0, 1, 2, ...)
};


class CanvasWidget : public QWidget {
    Q_OBJECT

public:
    explicit CanvasWidget(QWidget *parent = nullptr);

    void setCurrentClass(int classIndex);
    void clearSamples();
    const std::vector<Sample>& getSamples() const { return m_samples; }

signals:
    // Yeni nokta eklendiğinde MainWindow'a haber vermek için Qt sinyali
    void sampleAdded(int totalCount);

protected:
    void paintEvent(QPaintEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;

private:
    std::vector<Sample> m_samples;
    int m_currentClass = 0;

    QColor colorForClass(int label) const;
};

#endif // CANVASWIDGET_H




