#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>

using namespace cv;
using namespace std;

int main() {

    // ── Abrir cámara con backend V4L2 ────────────────────────────────────────
    VideoCapture cap(0, CAP_V4L2);
    if (!cap.isOpened()) {
        cerr << "Error: no se pudo abrir la cámara.\n";
        return -1;
    }

    // Intentar la mayor resolución posible
    vector<pair<int,int>> resoluciones = {{1280,720},{800,600},{640,480}};
    for (auto& r : resoluciones) {
        cap.set(CAP_PROP_FRAME_WIDTH,  r.first);
        cap.set(CAP_PROP_FRAME_HEIGHT, r.second);
        if (cap.get(CAP_PROP_FRAME_WIDTH) > 0) break;
    }

    int w = (int)cap.get(CAP_PROP_FRAME_WIDTH);
    int h = (int)cap.get(CAP_PROP_FRAME_HEIGHT);
    cout << "Resolución: " << w << "x" << h << "\n";
    cout << "Teclas: 'q' salir | '+'/'-' ajustar umbral\n";

    // ── Parámetros ajustables ────────────────────────────────────────────────
    int umbral       = 60;    // umbral de binarización
    int min_area     = 2000;  // área mínima de contorno válido

    Mat frame, gray, blur, binaria;

    while (true) {
        cap >> frame;
        if (frame.empty()) break;

        // 1. Preprocesamiento
        cvtColor(frame, gray, COLOR_BGR2GRAY);
        GaussianBlur(gray, blur, Size(7, 7), 0);
        threshold(blur, binaria, umbral, 255, THRESH_BINARY);

        // 2. Operaciones morfológicas para limpiar la máscara
        Mat kernel = getStructuringElement(MORPH_ELLIPSE, Size(9, 9));
        morphologyEx(binaria, binaria, MORPH_CLOSE, kernel);
        morphologyEx(binaria, binaria, MORPH_OPEN,  kernel);

        // 3. Encontrar contornos externos
        vector<vector<Point>> contornos;
        findContours(binaria, contornos, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

        Mat display = frame.clone();

        for (const auto& contorno : contornos) {
            if (contourArea(contorno) < min_area) continue;

            // 4. Calcular Convex Hull del contorno
            vector<Point> hull;
            convexHull(contorno, hull);

            // 5. Dibujar contorno original (azul) y hull (verde)
            vector<vector<Point>> c_wrap  = {contorno};
            vector<vector<Point>> h_wrap  = {hull};
            drawContours(display, c_wrap, 0, Scalar(255, 100, 0), 1);
            drawContours(display, h_wrap, 0, Scalar(0, 255, 0),   2);

            // 6. Calcular y mostrar defectos de convexidad
            vector<int> hull_idx;
            convexHull(contorno, hull_idx);

            if (hull_idx.size() > 3) {
                vector<Vec4i> defectos;
                convexityDefects(contorno, hull_idx, defectos);

                for (const auto& d : defectos) {
                    float profundidad = d[3] / 256.0f;
                    if (profundidad > 20) {  // ignorar defectos pequeños
                        Point inicio    = contorno[d[0]];
                        Point fin       = contorno[d[1]];
                        Point punto_mas_lejano = contorno[d[2]];
                        // Marcar el punto más alejado del hull (rojo)
                        circle(display, punto_mas_lejano, 5, Scalar(0, 0, 255), -1);
                        line(display, inicio, punto_mas_lejano, Scalar(0, 0, 200), 1);
                        line(display, fin,    punto_mas_lejano, Scalar(0, 0, 200), 1);
                    }
                }
            }

            // 7. Área del contorno vs área del hull (índice de convexidad)
            double area_contorno = contourArea(contorno);
            double area_hull     = contourArea(hull);
            double convexidad    = area_contorno / area_hull;

            string info = "Conv: " + to_string(convexidad).substr(0, 4);
            Rect bb = boundingRect(contorno);
            putText(display, info, Point(bb.x, bb.y - 8),
                    FONT_HERSHEY_SIMPLEX, 0.55, Scalar(0, 255, 255), 1);
        }

        // HUD con parámetros actuales
        string hud = "Umbral: " + to_string(umbral) +
                     "  |  Objetos: " + to_string(contornos.size());
        putText(display, hud, Point(10, 30),
                FONT_HERSHEY_SIMPLEX, 0.7, Scalar(255, 255, 0), 2);

        // Convertir máscara a BGR para mostrar
        Mat bin_bgr;
        cvtColor(binaria, bin_bgr, COLOR_GRAY2BGR);

        imshow("Convex Hull - Camara", display);
        imshow("Mascara Binaria",      bin_bgr);

        int key = waitKey(30);
        if (key == 'q' || key == 27) break;
        if (key == '+' && umbral < 250) { umbral += 5; cout << "Umbral: " << umbral << "\n"; }
        if (key == '-' && umbral > 5)   { umbral -= 5; cout << "Umbral: " << umbral << "\n"; }
    }

    cap.release();
    destroyAllWindows();
    return 0;
}
