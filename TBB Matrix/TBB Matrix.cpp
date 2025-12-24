#define _CRT_SECURE_NO_WARNINGS
#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <iomanip>
#include <string>

#ifdef _WIN32
#include <windows.h>
#endif

#include <tbb/parallel_for.h>
#include <tbb/blocked_range.h>
#include <tbb/tick_count.h>

using namespace std;

// --- SETTINGS ---
const int N = 2000;

const string RESET = "\033[0m";
const string RED = "\033[31m";
const string GREEN = "\033[32m";
const string YELLOW = "\033[33m";
const string CYAN = "\033[36m";
const string BOLD = "\033[1m";
const string MAGENTA = "\033[35m";


void setupConsole() {
#ifdef _WIN32
    HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD dwMode = 0;
    GetConsoleMode(hOut, &dwMode);
    dwMode |= ENABLE_VIRTUAL_TERMINAL_PROCESSING;
    SetConsoleMode(hOut, dwMode);
    system("chcp 65001 > nul");
#endif
}

void printLine(int width) {
    cout << CYAN << "+";
    for (int i = 0; i < width - 2; i++) cout << "-";
    cout << "+" << RESET << endl;
}

void printHeader(string title) {
    cout << endl;
    printLine(50);
    cout << CYAN << "| " << BOLD << YELLOW << left << setw(46) << title << CYAN << " |" << RESET << endl;
    printLine(50);
}

void printRow(string label, double value, string unit, string color = RESET) {
    cout << CYAN << "| " << RESET << left << setw(20) << label
        << color << right << setw(15) << fixed << setprecision(4) << value << " "
        << left << setw(9) << unit << CYAN << "|" << RESET << endl;
}

void printSpeedupBar(double speedup) {
    int total_width = 30;
    int filled = static_cast<int>(speedup * 2);
    if (filled > total_width) filled = total_width;

    cout << "  Visual: [";
    for (int i = 0; i < total_width; i++) {
        if (i < filled) cout << GREEN << "#" << RESET;
        else cout << ".";
    }
    cout << "] " << GREEN << speedup << "x" << RESET << endl;
}

void initMatrix(vector<vector<double>>& M) {
    tbb::parallel_for(tbb::blocked_range<int>(0, N),
        [&](const tbb::blocked_range<int>& r) {
            random_device rd;
            mt19937 gen(rd() + r.begin());
            uniform_real_distribution<> dis(0.0, 1.0);
            for (int i = r.begin(); i != r.end(); ++i) {
                for (int j = 0; j < N; ++j) {
                    M[i][j] = dis(gen);
                }
            }
        }
    );
}

void serialMultiply(const vector<vector<double>>& A, const vector<vector<double>>& B, vector<vector<double>>& C) {
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            double sum = 0;
            for (int k = 0; k < N; ++k) {
                sum += A[i][k] * B[k][j];
            }
            C[i][j] = sum;
        }
    }
}

void parallelMultiply(const vector<vector<double>>& A, const vector<vector<double>>& B, vector<vector<double>>& C) {
    tbb::parallel_for(tbb::blocked_range<int>(0, N),
        [&](const tbb::blocked_range<int>& r) {
            for (int i = r.begin(); i != r.end(); ++i) {
                for (int j = 0; j < N; ++j) {
                    double sum = 0;
                    for (int k = 0; k < N; ++k) {
                        sum += A[i][k] * B[k][j];
                    }
                    C[i][j] = sum;
                }
            }
        }
    );
}


int main() {
    setupConsole();

    printHeader("INTEL TBB BENCHMARK: Matrix Mul");
    cout << "  Matrix Size: " << BOLD << N << "x" << N << RESET << endl;
    cout << "  Elements:    " << BOLD << (long long)N * N << RESET << " doubles" << endl;
    printLine(50);

    cout << endl << YELLOW << "[ INFO ] Allocating & Initializing memory..." << RESET << endl;
    vector<vector<double>> A(N, vector<double>(N));
    vector<vector<double>> B(N, vector<double>(N));
    vector<vector<double>> C_serial(N, vector<double>(N));
    vector<vector<double>> C_parallel(N, vector<double>(N));

    initMatrix(A);
    initMatrix(B);
    cout << GREEN << "[ OK ]   Initialization complete." << RESET << endl << endl;

    cout << MAGENTA << "[ .... ] Running Serial (CPU Single Core)..." << RESET << endl;
    auto start_serial = chrono::high_resolution_clock::now();
    serialMultiply(A, B, C_serial);
    auto end_serial = chrono::high_resolution_clock::now();
    chrono::duration<double> duration_serial = end_serial - start_serial;
    cout << "\033[1A\033[2K";
    cout << GREEN << "[ DONE ] Serial execution finished." << RESET << endl;

    cout << MAGENTA << "[ .... ] Running Parallel (TBB Multi Core)..." << RESET << endl;
    tbb::tick_count start_tbb = tbb::tick_count::now();
    parallelMultiply(A, B, C_parallel);
    tbb::tick_count end_tbb = tbb::tick_count::now();
    double duration_parallel = (end_tbb - start_tbb).seconds();
    cout << "\033[1A\033[2K";
    cout << GREEN << "[ DONE ] Parallel execution finished." << RESET << endl;

    cout << endl;
    printLine(50);
    cout << CYAN << "| " << BOLD << left << setw(46) << "PERFORMANCE RESULTS" << CYAN << " |" << RESET << endl;
    printLine(50);
    printRow("Serial Time", duration_serial.count(), "sec", YELLOW);
    printRow("Parallel Time", duration_parallel, "sec", GREEN);

    double speedup = duration_serial.count() / duration_parallel;
    printLine(50);

    cout << endl << "  " << BOLD << "SPEEDUP FACTOR: " << GREEN << fixed << setprecision(2) << speedup << "x" << RESET << endl;
    printSpeedupBar(speedup);
    cout << endl;

    cout << "  Validation (C[0][0]):" << endl;
    cout << "  Serial:   " << C_serial[0][0] << endl;
    cout << "  Parallel: " << C_parallel[0][0] << endl;

    if (abs(C_serial[0][0] - C_parallel[0][0]) < 1e-9)
        cout << GREEN << "  [ SUCCESS ] Results match!" << RESET << endl;
    else
        cout << RED << "  [ ERROR ] Results do not match!" << RESET << endl;

    printLine(50);

    cout << "\nPress Enter to exit...";
    cin.get();

    return 0;
}