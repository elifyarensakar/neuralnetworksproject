#include "mlpnet.h"
#include <cmath>
#include <random>
#include <algorithm>

MLPNet::~MLPNet() {
    freeMemory();
}

void MLPNet::freeMemory() {
    for (double* ptr : m_weights)    delete[] ptr;
    for (double* ptr : m_bias)       delete[] ptr;
    for (double* ptr : m_prevDeltaW) delete[] ptr;
    for (double* ptr : m_prevDeltaB) delete[] ptr;
    for (double* ptr : m_outputs)    delete[] ptr;
    for (double* ptr : m_deltas)     delete[] ptr;

    m_weights.clear();
    m_bias.clear();
    m_prevDeltaW.clear();
    m_prevDeltaB.clear();
    m_outputs.clear();
    m_deltas.clear();
}

void MLPNet::computeZScore(const std::vector<Point2D>& samples) {
    int N = static_cast<int>(samples.size());
    if (N == 0) return;

    double sum1 = 0.0, sum2 = 0.0;
    for (const auto& s : samples) {
        sum1 += s.x1;
        sum2 += s.x2;
    }
    m_mean[0] = sum1 / N;
    m_mean[1] = sum2 / N;

    double var1 = 0.0, var2 = 0.0;
    for (const auto& s : samples) {
        var1 += (s.x1 - m_mean[0]) * (s.x1 - m_mean[0]);
        var2 += (s.x2 - m_mean[1]) * (s.x2 - m_mean[1]);
    }
    m_std[0] = std::sqrt(var1 / N);
    m_std[1] = std::sqrt(var2 / N);

    // Sıfıra bölme (division by zero) hatasını önlemek için güvenlik kontrolü
    if (m_std[0] < 1e-8) m_std[0] = 1.0;
    if (m_std[1] < 1e-8) m_std[1] = 1.0;
}

void MLPNet::allocateAndInit(const std::vector<int>& layerSizes) {
    // 1. Önceki eğitimden kalan eski bellek varsa temizle (Memory leak önlemi)
    freeMemory();
    m_layerSizes = layerSizes;

    int L = static_cast<int>(m_layerSizes.size());

    // 2. Her katman için çıkış (y) ve hata (delta) dizilerini ayır (L adet)
    for (int l = 0; l < L; ++l) {
        int count = m_layerSizes[l];
        double* outArr   = new double[count](); // () ile 0.0 olarak başlatılır
        double* deltaArr = new double[count]();
        m_outputs.push_back(outArr);
        m_deltas.push_back(deltaArr);
    }

    // Rastgele ağırlık üretici (-0.5 ile +0.5 arası)
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<double> dist(-0.5, 0.5);

    // 3. Her katman geçişi (köprü) için ağırlık, bias ve momentum dizilerini ayır (L - 1 adet)
    for (int l = 0; l < L - 1; ++l) {
        int prevCount = m_layerSizes[l];     // Kaynak katman nöron sayısı
        int nextCount = m_layerSizes[l + 1]; // Hedef katman nöron sayısı
        int wSize = nextCount * prevCount;   // 1D matris boyutu

        double* W      = new double[wSize];
        double* B      = new double[nextCount];
        double* prevDW = new double[wSize]();     // Başlangıçta önceki değişim 0.0
        double* prevDB = new double[nextCount](); // Başlangıçta önceki değişim 0.0

        for (int i = 0; i < wSize; ++i) {
            W[i] = dist(rng);
        }
        for (int j = 0; j < nextCount; ++j) {
            B[j] = dist(rng);
        }

        m_weights.push_back(W);
        m_bias.push_back(B);
        m_prevDeltaW.push_back(prevDW);
        m_prevDeltaB.push_back(prevDB);
    }
}



std::vector<double> MLPNet::trainClassification(
    const std::vector<Point2D>& samples,
    int numClasses,
    const std::vector<int>& hiddenLayers,
    double learningRate,
    double momentum,
    int maxEpochs,
    double targetError)


{
    std::vector<double> errorHistory;
    if (samples.empty() || numClasses < 2) return errorHistory;

    m_numClasses = numClasses;
    m_isRegression = false;
    int outNeurons = (numClasses == 2) ? 1 : numClasses;

    // Katman mimarisini oluştur: {2, gizli1, gizli2, ..., outNeurons}
    std::vector<int> layerSizes;
    layerSizes.push_back(2); // Giriş katmanı (x1, x2)
    for (int h : hiddenLayers) {
        if (h > 0) layerSizes.push_back(h);
    }
    layerSizes.push_back(outNeurons); // Çıkış katmanı

    computeZScore(samples);
    allocateAndInit(layerSizes);

    int L = static_cast<int>(m_layerSizes.size());
    int N = static_cast<int>(samples.size());

    for (int epoch = 0; epoch < maxEpochs; ++epoch) {
        double totalError = 0.0;

        for (const auto& s : samples) {
            // 0. Katman (Giriş): Z-Score normalizasyonu
            m_outputs[0][0] = (s.x1 - m_mean[0]) / m_std[0];
            m_outputs[0][1] = (s.x2 - m_mean[1]) / m_std[1];

            // --- 1. İLERİ BESLEME (Forward Pass) ---
            for (int l = 0; l < L - 1; ++l) {
                int prevCount = m_layerSizes[l];
                int nextCount = m_layerSizes[l + 1];

                for (int j = 0; j < nextCount; ++j) {
                    double net = m_bias[l][j];
                    for (int i = 0; i < prevCount; ++i) {
                        net += m_weights[l][(j * prevCount) + i] * m_outputs[l][i];
                    }
                    m_outputs[l + 1][j] = std::tanh(net);
                }
            }


            // --- 2. GERİ YAYILIM (Backpropagation) ---
            // 2a. Çıkış katmanı deltaları
            int last = L - 1;
            for (int k = 0; k < outNeurons; ++k) {
                double d = 0.0;
                if (m_numClasses == 2) {
                    d = (s.label == 0) ? 1.0 : -1.0;
                } else {
                    d = (s.label == k) ? 1.0 : -1.0;
                }

                double y = m_outputs[last][k];
                double err = d - y;
                totalError += 0.5 * err * err;

                m_deltas[last][k] = err * (1.0 - y * y);
            }

            // 2b. Gizli katman deltaları (sondan başa doğru)
            for (int l = L - 2; l >= 1; --l) {
                int currCount = m_layerSizes[l];
                int nextCount = m_layerSizes[l + 1];

                for (int i = 0; i < currCount; ++i) {
                    double sum = 0.0;
                    for (int j = 0; j < nextCount; ++j) {
                        sum += m_deltas[l + 1][j] * m_weights[l][(j * currCount) + i];
                    }
                    double y = m_outputs[l][i];
                    m_deltas[l][i] = sum * (1.0 - y * y);
                }
            }

            // --- 3. MOMENTUMLU AĞIRLIK VE BİAS GÜNCELLEME ---
            for (int l = 0; l < L - 1; ++l) {
                int prevCount = m_layerSizes[l];
                int nextCount = m_layerSizes[l + 1];

                for (int j = 0; j < nextCount; ++j) {
                    double delta = m_deltas[l + 1][j];

                    for (int i = 0; i < prevCount; ++i) {
                        int idx = (j * prevCount) + i;
                        double dW = (learningRate * delta * m_outputs[l][i])
                                    + (momentum * m_prevDeltaW[l][idx]);
                        m_weights[l][idx] += dW;
                        m_prevDeltaW[l][idx] = dW;
                    }

                    double dB = (learningRate * delta)
                                + (momentum * m_prevDeltaB[l][j]);
                    m_bias[l][j] += dB;
                    m_prevDeltaB[l][j] = dB;
                }
            }
        }

        double mse = totalError / (N * outNeurons);
        errorHistory.push_back(mse);

        if (mse < targetError) break;
    }

    m_trained = true;
    return errorHistory;
}

int MLPNet::predictClass(double x1, double x2) const {
    if (!m_trained || m_isRegression) return 0;

    int L = static_cast<int>(m_layerSizes.size());

    // 0. Katman (Giriş): Eğitimdeki Z-Score parametreleriyle normalize et
    m_outputs[0][0] = (x1 - m_mean[0]) / m_std[0];
    m_outputs[0][1] = (x2 - m_mean[1]) / m_std[1];

    // İleri besleme (Tüm gizli ve çıkış katmanları tanh)
    for (int l = 0; l < L - 1; ++l) {
        int prevCount = m_layerSizes[l];
        int nextCount = m_layerSizes[l + 1];

        for (int j = 0; j < nextCount; ++j) {
            double net = m_bias[l][j];
            for (int i = 0; i < prevCount; ++i) {
                net += m_weights[l][(j * prevCount) + i] * m_outputs[l][i];
            }
            m_outputs[l + 1][j] = std::tanh(net);
        }
    }

    int last = L - 1;
    if (m_numClasses == 2) {
        return (m_outputs[last][0] > 0.0) ? 0 : 1;
    }

    // 3 ve üzeri sınıf: en yüksek çıkışı veren nöron kazanır (argmax)
    int bestClass = 0;
    double bestVal = -2.0;
    int outNeurons = m_layerSizes[last];
    for (int k = 0; k < outNeurons; ++k) {
        if (m_outputs[last][k] > bestVal) {
            bestVal = m_outputs[last][k];
            bestClass = k;
        }
    }
    return bestClass;
}

std::vector<double> MLPNet::trainRegression(
    const std::vector<Point2D>& samples,
    const std::vector<int>& hiddenLayers,
    double learningRate,
    double momentum,
    int maxEpochs,
    double targetError)
{
    std::vector<double> errorHistory;
    if (samples.size() < 2) return errorHistory;

    m_isRegression = true;
    m_numClasses = 0;

    // Mimari: {1 (x1 girişi), gizli1, gizli2, ..., 1 (x2 çıkışı)}
    std::vector<int> layerSizes;
    layerSizes.push_back(1);
    for (int h : hiddenLayers) {
        if (h > 0) layerSizes.push_back(h);
    }
    layerSizes.push_back(1);

    computeZScore(samples);
    allocateAndInit(layerSizes);

    int L = static_cast<int>(m_layerSizes.size());
    int N = static_cast<int>(samples.size());

    for (int epoch = 0; epoch < maxEpochs; ++epoch) {
        double totalError = 0.0;

        for (const auto& s : samples) {
            double x1_norm = (s.x1 - m_mean[0]) / m_std[0];
            double x2_norm = (s.x2 - m_mean[1]) / m_std[1];

            m_outputs[0][0] = x1_norm;

            // --- 1. İLERİ BESLEME ---
            for (int l = 0; l < L - 1; ++l) {
                int prevCount = m_layerSizes[l];
                int nextCount = m_layerSizes[l + 1];
                bool isOutputLayer = (l == L - 2);

                for (int j = 0; j < nextCount; ++j) {
                    double net = m_bias[l][j];
                    for (int i = 0; i < prevCount; ++i) {
                        net += m_weights[l][(j * prevCount) + i] * m_outputs[l][i];
                    }
                    // Gizli katmanlarda tanh, çıkış katmanında doğrusal (aktivasyon yok)
                    m_outputs[l + 1][j] = isOutputLayer ? net : std::tanh(net);
                }
            }

            // --- 2. GERİ YAYILIM ---
            // 2a. Çıkış katmanı deltası (Doğrusal türev = 1)
            int last = L - 1;
            double y = m_outputs[last][0];
            double err = x2_norm - y;
            totalError += 0.5 * err * err;

            m_deltas[last][0] = err; // err * 1.0

            // 2b. Gizli katman deltaları (tanh türevi)
            for (int l = L - 2; l >= 1; --l) {
                int currCount = m_layerSizes[l];
                int nextCount = m_layerSizes[l + 1];

                for (int i = 0; i < currCount; ++i) {
                    double sum = 0.0;
                    for (int j = 0; j < nextCount; ++j) {
                        sum += m_deltas[l + 1][j] * m_weights[l][(j * currCount) + i];
                    }
                    double out = m_outputs[l][i];
                    m_deltas[l][i] = sum * (1.0 - out * out);
                }
            }

            // --- 3. MOMENTUMLU GÜNCELLEME ---
            for (int l = 0; l < L - 1; ++l) {
                int prevCount = m_layerSizes[l];
                int nextCount = m_layerSizes[l + 1];

                for (int j = 0; j < nextCount; ++j) {
                    double delta = m_deltas[l + 1][j];

                    for (int i = 0; i < prevCount; ++i) {
                        int idx = (j * prevCount) + i;
                        double dW = (learningRate * delta * m_outputs[l][i])
                                    + (momentum * m_prevDeltaW[l][idx]);
                        m_weights[l][idx] += dW;
                        m_prevDeltaW[l][idx] = dW;
                    }

                    double dB = (learningRate * delta)
                                + (momentum * m_prevDeltaB[l][j]);
                    m_bias[l][j] += dB;
                    m_prevDeltaB[l][j] = dB;
                }
            }
        }

        double mse = totalError / N;
        errorHistory.push_back(mse);

        if (mse < targetError) break;
    }

    m_trained = true;
    return errorHistory;
}

double MLPNet::predictRegression(double x1) const {
    if (!m_trained || !m_isRegression) return 0.0;

    int L = static_cast<int>(m_layerSizes.size());
    m_outputs[0][0] = (x1 - m_mean[0]) / m_std[0];

    for (int l = 0; l < L - 1; ++l) {
        int prevCount = m_layerSizes[l];
        int nextCount = m_layerSizes[l + 1];
        bool isOutputLayer = (l == L - 2);

        for (int j = 0; j < nextCount; ++j) {
            double net = m_bias[l][j];
            for (int i = 0; i < prevCount; ++i) {
                net += m_weights[l][(j * prevCount) + i] * m_outputs[l][i];
            }
            m_outputs[l + 1][j] = isOutputLayer ? net : std::tanh(net);
        }
    }

    double y_norm = m_outputs[L - 1][0];
    // Z-Score ters dönüşümü: normalize tahmini gerçek piksel koordinatına çevir
    return (y_norm * m_std[1]) + m_mean[1];
}
