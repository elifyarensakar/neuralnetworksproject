#ifndef SINGLELAYERNET_H
#define SINGLELAYERNET_H

#include <vector>

struct Point2D {
    double x1;
    double x2;
    int label;
};

class SingleLayerNet {
public:
    SingleLayerNet() = default;
    ~SingleLayerNet();


    std::vector<double> trainRegression(
        const std::vector<Point2D>& samples,
        double learningRate,
        int maxEpochs,
        double targetError
        );
    double predictRegression(double x1) const;

    // Sınıflandırma eğitimi: her epoch sonundaki ortalama hatayı (MSE) döndürür
    std::vector<double> trainClassification(
        const std::vector<Point2D>& samples,
        int numClasses,
        double learningRate,
        int maxEpochs,
        double targetError
        );

    // Eğitilmiş ağ ile herhangi bir (x1, x2) noktasının sınıfını tahmin eder
    int predictClass(double x1, double x2) const;

    bool isTrained() const { return m_trained; }

private:
    int m_numClasses = 0;
    int m_outNeurons = 0;
    bool m_trained = false;

    double m_regW = 0.0;
    double m_regB = 0.0;

    // Ağırlık ve bias : 1b pointer ile
    double* m_weights = nullptr;
    double* m_bias = nullptr;


    // Eğitimde hesaplanan Z-Score parametreleri (testte kullanmak için saklıyoruz)
    double m_mean[2] = {0.0, 0.0};
    double m_std[2]  = {1.0, 1.0};

    void computeZScore(const std::vector<Point2D>& samples);
    void initWeights(int outNeurons);
};

#endif // SINGLELAYERNET_H
