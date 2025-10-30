import sys
import cv2
import time
from ultralytics import YOLO
from PyQt5.QtWidgets import QApplication, QWidget, QPushButton, QVBoxLayout, QLabel, QHBoxLayout
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtGui import QImage, QPixmap, QFont

class YoloThread(QThread):
    senial_pixmap_cambio = pyqtSignal(QPixmap)
    stop_signal = False
    
    ancho_visualizacion = 640
    alto_visualizacion = 480

    def run(self):
        
        try:
            modelo = YOLO('yolov8n.pt') 
        except Exception:
            return

        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            return

        while not self.stop_signal:
            ret, frame = cap.read()
            if not ret:
                break

            results = modelo(frame, verbose=False)
            frame_anotado = results[0].plot() 

            rgb_imagen = cv2.cvtColor(frame_anotado, cv2.COLOR_BGR2RGB)
            
            h, w, ch = rgb_imagen.shape
            bytes_por_linea = ch * w
            formato_qt = QImage(rgb_imagen.data, w, h, bytes_por_linea, QImage.Format_RGB888)
            
            p = formato_qt.scaled(self.ancho_visualizacion, self.alto_visualizacion, Qt.KeepAspectRatio)
            pixmap = QPixmap.fromImage(p)

            self.senial_pixmap_cambio.emit(pixmap)

            time.sleep(0.03) 

        cap.release()
        


class App(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Detector de Personas YOLOv8 PyQt5")
        self.setGeometry(100, 100, 700, 700) 
        
        self.yolo_thread = None
        self.iniciar_ui()

    def iniciar_ui(self):
        
        main_layout = QVBoxLayout()
        
        etiqueta_titulo = QLabel("Deteccion de Objetos en Tiempo Real con YOLOv8")
        etiqueta_titulo.setFont(QFont("Arial", 16, QFont.Bold))
        etiqueta_titulo.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(etiqueta_titulo)
        
        self.etiqueta_estado = QLabel("Presione 'Iniciar' para comenzar la deteccion.")
        self.etiqueta_estado.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(self.etiqueta_estado)
        
        self.etiqueta_video = QLabel()
        self.etiqueta_video.setFixedSize(YoloThread.ancho_visualizacion, YoloThread.alto_visualizacion)
        self.etiqueta_video.setAlignment(Qt.AlignCenter)
        self.etiqueta_video.setStyleSheet("border: 2px solid #333; background-color: #000000;")
        main_layout.addWidget(self.etiqueta_video, alignment=Qt.AlignCenter) 

        control_layout = QHBoxLayout()
        
        self.boton_iniciar = QPushButton(" Iniciar Deteccion")
        self.boton_iniciar.clicked.connect(self.iniciar_deteccion)
        self.boton_iniciar.setStyleSheet("padding: 10px; background-color: #4CAF50; color: white; border-radius: 5px;")
        control_layout.addWidget(self.boton_iniciar)

        self.boton_detener = QPushButton(" Detener Deteccion")
        self.boton_detener.clicked.connect(self.detener_deteccion)
        self.boton_detener.setEnabled(False) 
        self.boton_detener.setStyleSheet("padding: 10px; background-color: #F44336; color: white; border-radius: 5px;")
        control_layout.addWidget(self.boton_detener)

        main_layout.addLayout(control_layout)
        
        self.setLayout(main_layout)

    def iniciar_deteccion(self):
        if self.yolo_thread and self.yolo_thread.isRunning():
            self.etiqueta_estado.setText("Ya esta en ejecucion.")
            return

        self.yolo_thread = YoloThread()
        
        self.yolo_thread.senial_pixmap_cambio.connect(self.actualizar_frame) 
        
        self.yolo_thread.start()
        
        self.etiqueta_estado.setText("Deteccion en curso... (Camara activa)")
        self.boton_iniciar.setEnabled(False)
        self.boton_detener.setEnabled(True)

    def actualizar_frame(self, pixmap):
        self.etiqueta_video.setPixmap(pixmap)

    def detener_deteccion(self):
        if self.yolo_thread:
            self.yolo_thread.stop()
            self.etiqueta_estado.setText("Deteccion detenida.")
            self.boton_iniciar.setEnabled(True)
            self.boton_detener.setEnabled(False)
            self.etiqueta_video.clear()

    def closeEvent(self, event):
        self.detener_deteccion()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = App()
    window.show()
    sys.exit(app.exec_())
