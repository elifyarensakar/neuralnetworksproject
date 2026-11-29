#include "mainwindow.h"
#include "ui_mainwindow.h"
#include "canvaswidget.h"

#include <QHBoxLayout>
#include <QVBoxLayout>
#include <QComboBox>
#include <QPushButton>
#include <QLabel>
#include <QSpinBox>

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

    // Sinyal-Slot bağlantıları (Arayüz olaylarını koda bağlama)
    connect(classCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
            canvas, &CanvasWidget::setCurrentClass);

    connect(clearBtn, &QPushButton::clicked,
            canvas, &CanvasWidget::clearSamples);

    connect(canvas, &CanvasWidget::sampleAdded, this, [countLabel](int total) {
        countLabel->setText("Ornek Sayisi: " + QString::number(total));
    });
}


MainWindow::~MainWindow()
{
    delete ui;
}
