#include "errorchartwidget.h"
#include <QPainter>
#include <algorithm>

ErrorChartWidget::ErrorChartWidget(QWidget *parent) : QWidget(parent) {
    setMinimumSize(260, 180);
}

void ErrorChartWidget::setErrors(const std::vector<double>& errors) {
    m_errors = errors;
    update();
}

void ErrorChartWidget::clear() {
    m_errors.clear();
    update();
}

void ErrorChartWidget::paintEvent(QPaintEvent * /*event*/) {
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, true);
    p.fillRect(rect(), Qt::white);

    int margin = 35;
    QRect plotArea(margin, 15, width() - margin - 10, height() - margin - 20);

    // Çerçeve ve eksenler
    p.setPen(QPen(Qt::black, 1));
    p.drawRect(plotArea);

    if (m_errors.size() < 2) {
        p.drawText(plotArea, Qt::AlignCenter, "Hata Grafigi (Egitim Bekleniyor)");
        return;
    }

    double maxErr = *std::max_element(m_errors.begin(), m_errors.end());
    if (maxErr < 1e-9) maxErr = 1.0;

    // Hata eğrisini çiz (kırmızı çizgi)
    p.setPen(QPen(Qt::red, 2));
    int n = static_cast<int>(m_errors.size());
    for (int i = 1; i < n; ++i) {
        double x1 = plotArea.left() + (double)(i - 1) / (n - 1) * plotArea.width();
        double y1 = plotArea.bottom() - (m_errors[i - 1] / maxErr) * plotArea.height();
        double x2 = plotArea.left() + (double)(i) / (n - 1) * plotArea.width();
        double y2 = plotArea.bottom() - (m_errors[i] / maxErr) * plotArea.height();
        p.drawLine(QPointF(x1, y1), QPointF(x2, y2));
    }

    // Eksen bilgi yazıları
    p.setPen(Qt::black);
    p.drawText(5, plotArea.top() + 10, QString::number(maxErr, 'f', 3));
    p.drawText(5, plotArea.bottom(), "0");
    p.drawText(plotArea.left(), height() - 5,
               QString("Epoch: %1 | Son MSE: %2").arg(n).arg(m_errors.back(), 0, 'f', 5));
}
