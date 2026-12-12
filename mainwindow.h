#ifndef MAINWINDOW_H
#define MAINWINDOW_H

#include "singlelayernet.h"
#include "mlpnet.h"

#include <QMainWindow>

QT_BEGIN_NAMESPACE
namespace Ui {
class MainWindow;
}
QT_END_NAMESPACE

class MainWindow : public QMainWindow
{
    Q_OBJECT

public:
    MainWindow(QWidget *parent = nullptr);
    ~MainWindow();

private:
    Ui::MainWindow *ui;
    SingleLayerNet m_singleNet;
    MLPNet m_mlpNet;
};
#endif // MAINWINDOW_H
