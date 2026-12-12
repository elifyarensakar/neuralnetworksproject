#ifndef MLPNET_H
#define MLPNET_H

#include <vector>
#include "singlelayernet.h"



class MLPNet{
public:
    MLPNet() = default;
    ~MLPNet();

    std::vector<double> trainClassification(
        const std::vector<Point2D>& samples,
        int numClasses,
        const std::vector<int>& hiddenLayers,
        double learningRate,
        double momentum,
        int maxEpochs,
        double targetError

    );

    int predictClass(double x1, double x2) const;

    std::vector<double> trainRegression(
        const std::vector<Point2D>& samples,
        const std::vector<int>& hiddenLayers,
        double learningRate,
        double momentum,
        int maxEpochs,
        double targetError
    );

    double predictRegression(double x1) const;

    bool isTrained() const {return m_trained; }

private:
    int m_numClasses = 0;
    bool m_trained = false;
    bool m_isRegression = false;

    // Katman boyutları: {giriş, gizli1, gizli2, ..., çıkış}
    std::vector<int> m_layerSizes;

    // Her katman geçişi için 1D pointer dizisi
    std::vector<double*> m_weights;    // Ağırlık matrisleri
    std::vector<double*> m_bias;       // Bias vektörleri

    // Momentum için bir önceki adımdaki değişimleri (Delta W) tutan pointerlar
    std::vector<double*> m_prevDeltaW;
    std::vector<double*> m_prevDeltaB;

    // İleri besleme çıkışları (y) ve geri yayılım hataları (delta) (Boyut: L)
    std::vector<double*> m_outputs;
    std::vector<double*> m_deltas;

    // Z-Score parametreleri
    double m_mean[2] = {0.0, 0.0};
    double m_std[2]  = {1.0, 1.0};

    void computeZScore(const std::vector<Point2D>& samples);
    void allocateAndInit(const std::vector<int>& layerSizes);
    void freeMemory();
};

#endif // MLPNET_H


