#include "mainwindow.h"
#include "ui_mainwindow.h"
#include "canvaswidget.h"
#include "errorchartwidget.h"

#include <QHBoxLayout>
#include <QVBoxLayout>
#include <QComboBox>
#include <QPushButton>
#include <QLabel>
#include <QSpinBox>
#include <QDoubleSpinBox>
#include <QLineEdit>
#include <QCheckBox>

MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent)
    , ui(new Ui::MainWindow)
{
    ui->setupUi(this);
    setWindowTitle("Yapay Sinir Aglari");

    // Ana düzen: Solda 2B tuval, sağda kontrol paneli
    QWidget *central = new QWidget(this);
    QHBoxLayout *mainLayout = new QHBoxLayout(central);

    CanvasWidget *canvas = new CanvasWidget(this);
    mainLayout->addWidget(canvas, 1);

    QVBoxLayout *panel = new QVBoxLayout();
    panel->addWidget(new QLabel("Aktif Sinif Secimi:"));

    panel->addWidget(new QLabel("Toplam Sinif Sayisi:"));
    QSpinBox *classCountSpin = new QSpinBox(this);
    classCountSpin->setRange(1, 20); // En az 2, en fazla 20 sınıf
    classCountSpin->setValue(3);     // Varsayılan 3 sınıf
    panel->addWidget(classCountSpin);

    panel->addWidget(new QLabel("Ogrenme Katsayisi (lr):"));
    QDoubleSpinBox *lrSpin = new QDoubleSpinBox(this);
    lrSpin->setDecimals(4);
    lrSpin->setRange(0.0001, 2.0);
    lrSpin->setSingleStep(0.01);
    lrSpin->setValue(0.05);
    panel->addWidget(lrSpin);

    panel->addWidget(new QLabel("Max Epoch:"));
    QSpinBox *epochSpin = new QSpinBox(this);
    epochSpin->setRange(10, 50000);
    epochSpin->setValue(1000);
    panel->addWidget(epochSpin);

    QPushButton *trainBtn = new QPushButton("Tek Katman Sınıflandırma", this);
    panel->addWidget(trainBtn);


    QPushButton *regBtn = new QPushButton("Tek Katman Regresyon", this);
    panel->addWidget(regBtn);

    panel->addWidget(new QLabel("Gizli Katmanlar (virgulle):"));
    QLineEdit *hiddenLayersEdit = new QLineEdit("6, 4", this);
    panel->addWidget(hiddenLayersEdit);
    QHBoxLayout *momLayout = new QHBoxLayout();
    QCheckBox *momentumCheck = new QCheckBox("Momentum", this);
    momentumCheck->setChecked(false); // Varsayılan kapalı

    QDoubleSpinBox *momentumSpin = new QDoubleSpinBox(this);
    momentumSpin->setDecimals(2);
    momentumSpin->setRange(0.00, 0.99);
    momentumSpin->setSingleStep(0.05);
    momentumSpin->setValue(0.90);
    momentumSpin->setEnabled(false); // Checkbox kapalıyken pasif

    connect(momentumCheck, &QCheckBox::toggled,
            momentumSpin, &QDoubleSpinBox::setEnabled);

    momLayout->addWidget(momentumCheck);
    momLayout->addWidget(momentumSpin);
    panel->addLayout(momLayout);

    QPushButton *mlpTrainBtn = new QPushButton("Cok Katman Sınıflandırm", this);
    panel->addWidget(mlpTrainBtn);

    QPushButton *mlpRegBtn = new QPushButton("Cok Katman Regresyon", this);
    panel->addWidget(mlpRegBtn);

    ErrorChartWidget *errorChart = new ErrorChartWidget(this);
    panel->addWidget(errorChart);

    QComboBox *classCombo = new QComboBox(this);
    connect(classCountSpin, QOverload<int>::of(&QSpinBox::valueChanged),
            this, [classCombo](int count) {
                classCombo->clear();
                for (int i = 0; i < count; ++i) {
                    classCombo->addItem("Sinif " + QString::number(i));
                }
            });
    panel->addWidget(classCombo);

    QLabel *countLabel = new QLabel("Ornek Sayisi: 0", this);
    panel->addWidget(countLabel);

    QPushButton *clearBtn = new QPushButton("Temizle", this);
    panel->addWidget(clearBtn);
    panel->addStretch();

    mainLayout->addLayout(panel);
    setCentralWidget(central);

    // Arayüz olaylarını koda bağlama
    connect(classCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
            canvas, &CanvasWidget::setCurrentClass);

    connect(clearBtn, &QPushButton::clicked,
            canvas, &CanvasWidget::clearSamples);
    connect(clearBtn, &QPushButton::clicked, errorChart, &ErrorChartWidget::clear);

    connect(trainBtn, &QPushButton::clicked, this, [=]() {
        const auto &rawSamples = canvas->getSamples();
        if (rawSamples.empty()) return;

        // CanvasWidget verisini saf C++ Point2D vektörüne aktar
        std::vector<Point2D> data;
        data.reserve(rawSamples.size());
        for (const auto &s : rawSamples) {
            data.push_back({s.x1, s.x2, s.label});
        }

        // 1. Ağı eğit
        int numClasses = classCountSpin->value();
        auto errors = m_singleNet.trainClassification(
            data, numClasses, lrSpin->value(), epochSpin->value(), 0.001
            );
        errorChart->setErrors(errors);

        // 2. Tüm 2B uzayı piksel piksel test edip karar bölgelerini boya
        int W = canvas->width();
        int H = canvas->height();
        QImage map(W, H, QImage::Format_RGB32);
        map.fill(Qt::white);

        for (int py = 0; py < H; py += 2) {
            for (int px = 0; px < W; px += 2) {
                double x1 = static_cast<double>(px - W / 2);
                double x2 = static_cast<double>(H / 2 - py);
                int pred = m_singleNet.predictClass(x1, x2);
                QColor col = canvas->regionColorForClass(pred);
                map.setPixelColor(px, py, col);
                if (px + 1 < W) map.setPixelColor(px + 1, py, col);
                if (py + 1 < H) map.setPixelColor(px, py + 1, col);
                if (px + 1 < W && py + 1 < H) map.setPixelColor(px + 1, py + 1, col);
            }
        }
        canvas->setDecisionMap(map);
    });

    connect(canvas, &CanvasWidget::sampleAdded, this, [countLabel](int total) {
        countLabel->setText("Ornek Sayisi: " + QString::number(total));
    });

    connect(regBtn, &QPushButton::clicked, this, [=]() {
        const auto &rawSamples = canvas->getSamples();
        if (rawSamples.size() < 2) return;

        std::vector<Point2D> data;
        data.reserve(rawSamples.size());
        for (const auto &s : rawSamples) {
            data.push_back({s.x1, s.x2, s.label});
        }

        auto errors = m_singleNet.trainRegression(
            data, lrSpin->value(), epochSpin->value(), 0.0001
            );
        errorChart->setErrors(errors);

        // Soldan sağa tüm x1 değerleri için tahmin edilen x2'yi hesapla
        int W = canvas->width();
        std::vector<QPointF> curve;
        for (int px = 0; px < W; px += 4) {
            double x1 = static_cast<double>(px - W / 2);
            double x2_pred = m_singleNet.predictRegression(x1);
            curve.push_back(QPointF(x1, x2_pred));
        }
        canvas->setRegressionCurve(curve);
    });

        auto parseHiddenLayers = [hiddenLayersEdit]() -> std::vector<int> {
        std::vector<int> layers;
        QStringList parts = hiddenLayersEdit->text().split(',', Qt::SkipEmptyParts);
        for (const QString &p : parts) {
            bool ok = false;
            int val = p.trimmed().toInt(&ok);
            if (ok && val > 0) layers.push_back(val);
        }
        return layers;
    };

            // 1. Çok Katmanlı Sınıflandırma Butonu
            connect(mlpTrainBtn, &QPushButton::clicked, this, [=]() {
                const auto &rawSamples = canvas->getSamples();
                if (rawSamples.empty()) return;

                std::vector<Point2D> data;
                data.reserve(rawSamples.size());
                for (const auto &s : rawSamples) {
                    data.push_back({s.x1, s.x2, s.label});
                }

                int numClasses = classCountSpin->value();
                std::vector<int> hidden = parseHiddenLayers();
                double mom = momentumCheck->isChecked() ? momentumSpin->value() : 0.0;

                auto errors = m_mlpNet.trainClassification(
                    data, numClasses, hidden, lrSpin->value(), mom, epochSpin->value(), 0.001
                    );
                errorChart->setErrors(errors);

                int W = canvas->width();
                int H = canvas->height();
                QImage map(W, H, QImage::Format_RGB32);
                map.fill(Qt::white);

                for (int py = 0; py < H; py += 2) {
                    for (int px = 0; px < W; px += 2) {
                        double x1 = static_cast<double>(px - W / 2);
                        double x2 = static_cast<double>(H / 2 - py);
                        int pred = m_mlpNet.predictClass(x1, x2);
                        QColor col = canvas->regionColorForClass(pred);
                        map.setPixelColor(px, py, col);
                        if (px + 1 < W) map.setPixelColor(px + 1, py, col);
                        if (py + 1 < H) map.setPixelColor(px, py + 1, col);
                        if (px + 1 < W && py + 1 < H) map.setPixelColor(px + 1, py + 1, col);
                    }
                }
                canvas->setDecisionMap(map);
            });

            // 2. Çok Katmanlı Regresyon Butonu
            connect(mlpRegBtn, &QPushButton::clicked, this, [=]() {
                const auto &rawSamples = canvas->getSamples();
                if (rawSamples.size() < 2) return;

                std::vector<Point2D> data;
                data.reserve(rawSamples.size());
                for (const auto &s : rawSamples) {
                    data.push_back({s.x1, s.x2, s.label});
                }

                std::vector<int> hidden = parseHiddenLayers();
                double mom = momentumCheck->isChecked() ? momentumSpin->value() : 0.0;

                auto errors = m_mlpNet.trainRegression(
                    data, hidden, lrSpin->value(), mom, epochSpin->value(), 0.0005
                    );
                errorChart->setErrors(errors);

                int W = canvas->width();
                std::vector<QPointF> curve;
                for (int px = 0; px < W; px += 4) {
                    double x1 = static_cast<double>(px - W / 2);
                    double x2_pred = m_mlpNet.predictRegression(x1);
                    curve.push_back(QPointF(x1, x2_pred));
                }
                canvas->setRegressionCurve(curve);
            });


}


MainWindow::~MainWindow()
{
    delete ui;
}
