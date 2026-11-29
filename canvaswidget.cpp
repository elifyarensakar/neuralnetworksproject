#include "canvaswidget.h"
#include <QPainter>
#include <QMouseEvent>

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
}
