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

def get_result(result: HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global detection_result
    detection_result = result

def draw_landmarks_on_image(rgb_image, detection_result):
    hand_landmarks_list = detection_result.hand_landmarks
    annotated_image = np.copy(rgb_image)

    for idx in range(len(hand_landmarks_list)):
        hand_landmarks = hand_landmarks_list[idx]
        hand_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
        hand_landmarks_proto.landmark.extend([
            landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in hand_landmarks
        ])
        solutions.drawing_utils.draw_landmarks(
            annotated_image,
            hand_landmarks_proto,
            solutions.hands.HAND_CONNECTIONS,
            solutions.drawing_styles.get_default_hand_landmarks_style(),
            solutions.drawing_styles.get_default_hand_connections_style()
        )

    return annotated_image

# --------------------------------------------------------------
# Configuración de Pygame
pygame.init()
screen = pygame.display.set_mode((800, 800))  # Tamaño de pantalla 800x800
clock = pygame.time.Clock()

# Parámetros del cuadrado de líneas
square_size = 600
half_size = square_size // 2  # Mitad del tamaño del cuadrado
center_position = (400, 400)  # Posición fija en el centro de la pantalla
rotation_angle = 0  # Ángulo inicial del cuadrado

# Parámetros del círculo
circle_radius = 20
circle_position = [400, 400]  # Posición inicial del círculo
circle_velocity = [3, 3]  # Velocidad inicial del círculo

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=get_result
)

# --------------------------------------------------------------
# Función para verificar colisión con las paredes
def check_collision(circle_pos, square_vertices, radius):
    # Convertir el cuadrado a segmentos de línea
    edges = [
        (square_vertices[0], square_vertices[1]),  # Línea superior
        (square_vertices[1], square_vertices[2]),  # Línea derecha
        (square_vertices[2], square_vertices[3]),  # Línea inferior
        (square_vertices[3], square_vertices[0])   # Línea izquierda
    ]
    for edge in edges:
        p1, p2 = edge
        # Calcular la distancia mínima entre el círculo y el segmento
        distance = point_to_segment_distance(circle_pos, p1, p2)
        if distance <= radius:
            return edge  # Retornar la pared con la que colisiona
    return None

def point_to_segment_distance(point, p1, p2):
    # Distancia de un punto a un segmento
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

        if detection_result is not None:
            image = draw_landmarks_on_image(mp_image.numpy_view(), detection_result)
            if len(detection_result.hand_landmarks) > 0:
                landmarks = detection_result.hand_landmarks[0]

                # Coordenadas del punto 0 (base de la palma) y punto 9 (base del dedo medio)
                palm_base = landmarks[0]
                middle_base = landmarks[9]

                # Calcular el ángulo de rotación
                palm_x, palm_y = int(palm_base.x * 800), int(palm_base.y * 800)
                middle_x, middle_y = int(middle_base.x * 800), int(middle_base.y * 800)
                rotation_angle = math.atan2(middle_y - palm_y, middle_x - palm_x)  # Ángulo en radianes

        # Actualizar posición del círculo
        circle_position[0] += circle_velocity[0]
        circle_position[1] += circle_velocity[1]

        # Calcular los vértices transformados del cuadrado
        vertices = [
            (-half_size, -half_size),  # Esquina superior izquierda
            (half_size, -half_size),  # Esquina superior derecha
            (half_size, half_size),   # Esquina inferior derecha
            (-half_size, half_size)   # Esquina inferior izquierda
        ]
        transformed_vertices = [
            (
                int(center_position[0] + v[0] * math.cos(rotation_angle) - v[1] * math.sin(rotation_angle)),
                int(center_position[1] + v[0] * math.sin(rotation_angle) + v[1] * math.cos(rotation_angle))
            )
            for v in vertices
        ]

        # Detectar colisiones del círculo con las paredes
        collision_edge = check_collision(circle_position, transformed_vertices, circle_radius)
        if collision_edge:
            # Invertir la dirección del círculo dependiendo de la colisión
            p1, p2 = collision_edge
            normal = (p2[1] - p1[1], p1[0] - p2[0])  # Vector normal
            normal_mag = math.sqrt(normal[0]**2 + normal[1]**2)
            normal = (normal[0] / normal_mag, normal[1] / normal_mag)  # Normalizar
            dot_product = circle_velocity[0] * normal[0] + circle_velocity[1] * normal[1]
            circle_velocity[0] -= 2 * dot_product * normal[0]
            circle_velocity[1] -= 2 * dot_product * normal[1]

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