# Actualización del código para controlar el laberinto con MediaPipe
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2
import numpy as np
import cv2
import time
import pygame
import math

model_path = 'hand_landmarker.task'

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
HandLandmarkerResult = mp.tasks.vision.HandLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode
detection_result = None

# MediaPipe: función de callback para procesar los resultados
def get_result(result: HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global detection_result
    detection_result = result

# --------------------------------------------------------------
# Configuración de Pygame
pygame.init()
screen = pygame.display.set_mode((800, 800))  # Tamaño de pantalla 800x800
clock = pygame.time.Clock()

# Parámetros del laberinto (cuadrado)
square_size = 600
half_size = square_size // 2  # Mitad del tamaño del cuadrado
center_position = [400, 400]  # Centro inicial del cuadrado
rotation_angle = 0  # Ángulo inicial del cuadrado

# Parámetros del círculo
circle_radius = 20
circle_position = [400, 400]  # Posición inicial del círculo
circle_velocity = [3, 3]  # Velocidad inicial del círculo

# Configuración de MediaPipe
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=get_result
)

# --------------------------------------------------------------
# Función para calcular la distancia de un punto a un segmento
def point_to_segment_distance(point, p1, p2):
    px, py = point
    x1, y1 = p1
    x2, y2 = p2
    line_mag = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    if line_mag == 0:
        return math.sqrt((px - x1)**2 + (py - y1)**2)
    u = ((px - x1) * (x2 - x1) + (py - y1) * (y2 - y1)) / line_mag**2
    u = max(0, min(1, u))
    ix = x1 + u * (x2 - x1)
    iy = y1 + u * (y2 - y1)
    return math.sqrt((px - ix)**2 + (py - iy)**2)

# --------------------------------------------------------------
# MediaPipe Hand Tracking + Pygame
with HandLandmarker.create_from_options(options) as landmarker:
    cap = cv2.VideoCapture(0)
    running = True
    prev_palm_position = None  # Posición previa de la palma

    while cap.isOpened() and running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        success, image = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            continue

        # Procesar la imagen
        image = cv2.flip(image, 1)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
        frame_timestamp_ms = int(time.time() * 1000)
        landmarker.detect_async(mp_image, frame_timestamp_ms)

        if detection_result is not None and len(detection_result.hand_landmarks) > 0:
            landmarks = detection_result.hand_landmarks[0]

            # Coordenadas del punto 0 (base de la palma)
            palm_base = landmarks[0]
            palm_x, palm_y = int(palm_base.x * 800), int(palm_base.y * 800)

            # Calcular desplazamiento basado en el movimiento de la mano
            if prev_palm_position is not None:
                dx = palm_x - prev_palm_position[0]
                dy = palm_y - prev_palm_position[1]
                center_position[0] += dx
                center_position[1] += dy

            # Actualizar posición previa
            prev_palm_position = (palm_x, palm_y)

            # Calcular rotación usando puntos 0 (palma) y 9 (base del dedo medio)
            middle_base = landmarks[9]
            middle_x, middle_y = int(middle_base.x * 800), int(middle_base.y * 800)
            rotation_angle = math.atan2(middle_y - palm_y, middle_x - palm_x)  # Ángulo en radianes

        # Calcular los vértices transformados del cuadrado
        vertices = [
            (-half_size, -half_size),
            (half_size, -half_size),
            (half_size, half_size),
            (-half_size, half_size)
        ]
        transformed_vertices = [
            (
                int(center_position[0] + v[0] * math.cos(rotation_angle) - v[1] * math.sin(rotation_angle)),
                int(center_position[1] + v[0] * math.sin(rotation_angle) + v[1] * math.cos(rotation_angle))
            )
            for v in vertices
        ]

        # Dibujar todo en la pantalla
        screen.fill((255, 255, 255))  # Fondo blanco

        # Dibujar el cuadrado
        for i in range(4):
            pygame.draw.line(screen, (0, 0, 0), transformed_vertices[i], transformed_vertices[(i+1)%4], 3)

        # Dibujar el círculo
        pygame.draw.circle(screen, (0, 0, 255), (int(circle_position[0]), int(circle_position[1])), circle_radius)

        pygame.display.flip()
        clock.tick(60)

        # Mostrar el feed de la cámara con MediaPipe
        cv2.imshow('MediaPipe Hands', image)
        if cv2.waitKey(5) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
pygame.quit()
