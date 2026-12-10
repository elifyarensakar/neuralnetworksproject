#include "singlelayernet.h"
#include <cmath>
#include <random>

void SingleLayerNet::computeZScore(const std::vector<Point2D>& samples) {
    int N = static_cast<int>(samples.size());
    m_mean[0] = m_mean[1] = 0.0;
    for (const auto& s : samples) {
        m_mean[0] += s.x1;
        m_mean[1] += s.x2;
    }
    m_mean[0] /= N;
    m_mean[1] /= N;

    m_std[0] = m_std[1] = 0.0;
    for (const auto& s : samples) {
        m_std[0] += (s.x1 - m_mean[0]) * (s.x1 - m_mean[0]);
        m_std[1] += (s.x2 - m_mean[1]) * (s.x2 - m_mean[1]);
    }
    m_std[0] = std::sqrt(m_std[0] / N);
    m_std[1] = std::sqrt(m_std[1] / N);

    // Sıfıra bölme (tüm noktalar aynı çizgideyse) koruması
    if (m_std[0] < 1e-6) m_std[0] = 1.0;
    if (m_std[1] < 1e-6) m_std[1] = 1.0;
}

void SingleLayerNet::initWeights(int outNeurons) { //initial weightslerin tastgele oluşturulduğu fonksiyon
    // Önceden ayrılmış bir bellek varsa,sızıntıyı önlemek için delete.
    if (m_weights != nullptr ){
        delete[] m_weights;
        delete[] m_bias;
    }

    m_weights = new double[outNeurons * 2]; // Toplam ağırlık sayısı = (Nöron s.)x(Giriş s.)(2D uzayda giriş sayısı hep 2)
    m_bias = new double[outNeurons];

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(-0.5,0.5);

    for (int k=0 ; k< outNeurons; ++k){
        m_weights[(k * 2) + 0] = dist(rng); //k.nötonun 0.girişi (x1)

        // k. nöronun 1. girişi (x2 )
        m_weights[(k * 2) + 1] = dist(rng);

        // Bias tek boyutlu olduğu için direkt k. nörona atıyoruz
        m_bias[k] = dist(rng);
    }
}



std::vector<double> SingleLayerNet::trainClassification(
    const std::vector<Point2D>& samples,
    int numClasses,
    double learningRate,
    int maxEpochs,
    double targetError)
{
    std::vector<double> errorHistory;
    if (samples.empty() || numClasses < 2) return errorHistory;

    m_numClasses = numClasses;
    m_outNeurons = (numClasses == 2) ? 1 : numClasses;

    computeZScore(samples);
    initWeights(m_outNeurons);

    int N = static_cast<int>(samples.size());

    for (int epoch = 0; epoch < maxEpochs; ++epoch) { // max tur sayısı bitince veya hedef hataya gelince eğitim dururç
        double totalError = 0.0;

        for (const auto& s : samples) {
            // 1. Z-Score normalizasyonu
            double x[2] = {
                (s.x1 - m_mean[0]) / m_std[0],
                (s.x2 - m_mean[1]) / m_std[1]
            };

            //  Her çıkış nöronu için ileri besleme ve  delta güncellemesi
            for (int k = 0; k < m_outNeurons; ++k) {
                // Hedef değer (d_k)
                double d = 0.0;
                if (m_numClasses == 2) {
                    d = (s.label == 0) ? 1.0 : -1.0;
                } else {
                    d = (s.label == k) ? 1.0 : -1.0;
                }

                // İleri besleme: net ve y = tanh(net)
                double net = (m_weights[(k * 2) + 0] * x[0]) + (m_weights[(k * 2) + 1] * x[1]) + m_bias[k];
                double y   = std::tanh(net);

                // Hata biriktirme: 0.5 * (d - y)^2
                double err = d - y;
                totalError += 0.5 * err * err;

                // Delta kuralı: delta = (d - y) * (1 - y^2) (TANH FONK. TÜREVİ)
                double delta = err * (1.0 - y * y);

                // Ağırlık ve bias güncelleme -Bu şekilde ysa öğrenir.
                m_weights[(k * 2) + 0] += learningRate * delta * x[0];
                m_weights[(k * 2) + 1] += learningRate * delta * x[1];
                m_bias[k]              += learningRate * delta;
            }
        }

        double mse = totalError / (N * m_outNeurons);
        errorHistory.push_back(mse);

        if (mse < targetError) break; // Hedef hataya ulaşıldıysa erken dur
    }

    m_trained = true;
    return errorHistory;
}

int SingleLayerNet::predictClass(double x1, double x2) const {
    if (!m_trained) return 0;

    // Test noktasını EĞİTİMDEKİ mean ve std ile normalize et
    double x[2] = {
        (x1 - m_mean[0]) / m_std[0],
        (x2 - m_mean[1]) / m_std[1]
    };

    if (m_numClasses == 2) {
        double net = (m_weights[0] * x[0]) + (m_weights[1] * x[1]) + m_bias[0];
        return (std::tanh(net) > 0.0) ? 0 : 1;
    }

    // 3 ve üzeri sınıf: en yüksek çıkışı veren nöron kazanır (argmax)
    int bestClass = 0;
    double bestVal = -2.0;
    for (int k = 0; k < m_outNeurons; ++k) {
        double net = (m_weights[(k * 2) + 0] * x[0]) + (m_weights[(k * 2) + 1] * x[1]) + m_bias[k]; // İLERİ BESLEME
        double y   = std::tanh(net);
        if (y > bestVal) {
            bestVal = y;
            bestClass = k;
        }
    }
    return bestClass;
}
std::vector<double> SingleLayerNet::trainRegression(
    const std::vector<Point2D>& samples,
    double learningRate,
    int maxEpochs,
    double targetError)
{
    std::vector<double> errorHistory;
    if (samples.size() < 2) return errorHistory;

    // Hem x1 (indeks 0) hem x2 (indeks 1) için Z-Score ortalama ve std hesapla
    computeZScore(samples);

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(-0.5, 0.5);
    m_regW = dist(rng);
    m_regB = dist(rng);

    int N = static_cast<int>(samples.size());

    for (int epoch = 0; epoch < maxEpochs; ++epoch) {
        double totalError = 0.0;

        for (const auto& s : samples) {
            double x1_norm = (s.x1 - m_mean[0]) / m_std[0];
            double x2_norm = (s.x2 - m_mean[1]) / m_std[1]; // Hedef (d)

            // İleri besleme (Doğrusal aktivasyon: tanh yok!)
            double y = m_regW * x1_norm + m_regB;

            // Hata ve türev (linear türevi = 1 olduğu için delta = err)
            double err = x2_norm - y;
            totalError += 0.5 * err * err;

            // Eğitimi yapan ağırlık güncelleme satırları
            m_regW += learningRate * err * x1_norm;
            m_regB += learningRate * err;
        }

        double mse = totalError / N;
        errorHistory.push_back(mse);
        if (mse < targetError) break;
    }

    m_trained = true;
    return errorHistory;
}

double SingleLayerNet::predictRegression(double x1) const {
    double x1_norm = (x1 - m_mean[0]) / m_std[0];
    double y_norm  = m_regW * x1_norm + m_regB;
    // Denormalizasyon: gerçek x2 koordinatına geri dön
    return y_norm * m_std[1] + m_mean[1];
}

SingleLayerNet::~SingleLayerNet() {//new ile aldığımız belleği iade için destructor
    if (m_weights != nullptr) {
        delete[] m_weights;
        delete[] m_bias;
    }
}
