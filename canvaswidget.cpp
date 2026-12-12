#include "canvaswidget.h"
#include <QPainter>
#include <QMouseEvent>

void CanvasWidget::setRegressionCurve(const std::vector<QPointF>& points) {
    m_decisionMap = QImage(); // Sınıflandırma arka planını temizle
    m_regressionCurve = points;
    update();
}

void CanvasWidget::setDecisionMap(const QImage &img) {
    m_decisionMap = img;
    m_regressionCurve.clear();
    update();
}

QColor CanvasWidget::regionColorForClass(int label) const {
    QColor base = colorForClass(label);

    int r = (base.red()   + 255 * 3) / 4;
    int g = (base.green() + 255 * 3) / 4;
    int b = (base.blue()  + 255 * 3) / 4;
    return QColor(r, g, b);
}
CanvasWidget::CanvasWidget(QWidget *parent)
    : QWidget(parent)
{
    setMinimumSize(500, 500);
    setAutoFillBackground(true);
}

void CanvasWidget::setCurrentClass(int classIndex) {
    m_currentClass = classIndex;
}

void CanvasWidget::clearSamples() {
    m_samples.clear();
    m_decisionMap = QImage();
    m_regressionCurve.clear();
    update(); // paintEvent'i tekrar tetikler
    emit sampleAdded(0);
}

QColor CanvasWidget::colorForClass(int label) const {
    switch (label) {
    case 0: return Qt::black;
    case 1: return Qt::red;
    case 2: return Qt::blue;
    case 3: return Qt::darkGreen;
    case 4: return QColor(255, 140, 0); // Turuncu
    case 5: return Qt::darkMagenta;
    default: int hue = (label * 67) % 360;
        return QColor::fromHsv(hue, 220, 190);
    }
}

void CanvasWidget::mousePressEvent(QMouseEvent *event) {
    if (event->button() != Qt::LeftButton) return;

    int px = event->pos().x();
    int py = event->pos().y();

    // Piksel -> Merkez orijinli (x1, x2) dönüşümü
    Sample s;
    s.x1 = static_cast<double>(px - width() / 2);
    s.x2 = static_cast<double>(height() / 2 - py);
    s.label = m_currentClass;

    m_samples.push_back(s);
    emit sampleAdded(static_cast<int>(m_samples.size()));
    update(); // Tuvali yeniden çiz
}

void CanvasWidget::paintEvent(QPaintEvent * /*event*/) {
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing, true);

    // 1. Beyaz arka plan
    painter.fillRect(rect(), Qt::white);
    if (!m_decisionMap.isNull()) {
        painter.drawImage(0, 0, m_decisionMap);
    }

    // 2. Merkez X ve Y eksenleri
    int cx = width() / 2;
    int cy = height() / 2;
    painter.setPen(QPen(Qt::black, 2));
    painter.drawLine(cx, 0, cx, height());
    painter.drawLine(0, cy, width(), cy);

    // 3. Toplanan örnekleri "+" işareti olarak çiz
    for (const Sample &s : m_samples) {
        int px = static_cast<int>(s.x1) + cx;
        int py = cy - static_cast<int>(s.x2);

        painter.setPen(QPen(colorForClass(s.label), 3));
        painter.drawLine(px - 5, py, px + 5, py);
        painter.drawLine(px, py - 5, px, py + 5);
    }

    // 4. Regresyon doğrusu / eğrisi varsa çiz
    if (m_regressionCurve.size() >= 2) {
        painter.setPen(QPen(QColor(0, 150, 0), 3)); // Koyu yeşil çizgi
        for (size_t i = 1; i < m_regressionCurve.size(); ++i) {
            int xA = static_cast<int>(m_regressionCurve[i - 1].x()) + cx;
            int yA = cy - static_cast<int>(m_regressionCurve[i - 1].y());
            int xB = static_cast<int>(m_regressionCurve[i].x()) + cx;
            int yB = cy - static_cast<int>(m_regressionCurve[i].y());
            painter.drawLine(xA, yA, xB, yB);
        }
    }
}
