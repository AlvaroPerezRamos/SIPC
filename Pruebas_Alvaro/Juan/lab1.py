import mediapipe as mp
import numpy as np
import cv2
import time
import pygame
import math
import pymunk  # Importando pymunk para la simulación física

# Configuración del modelo de MediaPipe
model_path = 'hand_landmarker.task'

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
HandLandmarkerResult = mp.tasks.vision.HandLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode
detection_result = None

# Función para obtener el resultado de la detección
def get_result(result: HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global detection_result
    detection_result = result

# Función para dibujar los puntos de la mano en la imagen
def draw_landmarks_on_image(rgb_image, detection_result):
    annotated_image = np.copy(rgb_image)

    for hand_landmarks in detection_result.hand_landmarks:
        for landmark in hand_landmarks:
            x = int(landmark.x * annotated_image.shape[1])
            y = int(landmark.y * annotated_image.shape[0])
            cv2.circle(annotated_image, (x, y), 5, (0, 255, 0), -1)

        # Conectar los puntos de referencia de la mano
        for connection in mp.solutions.hands.HAND_CONNECTIONS:
            start_idx, end_idx = connection
            start = hand_landmarks[start_idx]
            end = hand_landmarks[end_idx]
            start_point = (int(start.x * annotated_image.shape[1]), int(start.y * annotated_image.shape[0]))
            end_point = (int(end.x * annotated_image.shape[1]), int(end.y * annotated_image.shape[0]))
            cv2.line(annotated_image, start_point, end_point, (255, 0, 0), 2)

    return annotated_image

# Clase Laberinto con líneas horizontales y la primera línea vertical
class Laberinto:
    def __init__(self, center_position, size, space):
        self.center = center_position
        self.size = size
        self.space = space
        self.rotation_angle = 0  # Ángulo inicial
        self.horizontal_lines = []  # Lista de líneas horizontales
        self.vertical_line = None  # Para la línea vertical extra
        self.space = pymunk.Space()  # Crear un espacio de pymunk

        # Crear un cuerpo de pymunk para el laberinto
        self.body = pymunk.Body(1, pymunk.moment_for_box(1, (size, size)))  # Corregido aquí
        self.body.position = center_position
        self.shape = pymunk.Poly.create_box(self.body, (size, size))
        self.space.add(self.body, self.shape)

        # Definir las líneas horizontales a 100 píxeles de distancia
        half_size = self.size // 2
        spacing = 100
        num_lines = (self.size // spacing) - 1  # Para evitar líneas fuera del cuadrado
        for i in range(num_lines):
            y_position = self.center[1] - self.size // 2 + (i + 1) * spacing
            line_start = (self.center[0] - half_size, y_position)
            line_end = (self.center[0] + half_size, y_position)
            
            # Si es una línea impar (por ejemplo la primera, tercera, etc.), le quitamos 100 al final
            if i % 2 == 0:
                line_end = (line_end[0] - 100, line_end[1])
            # Si es una línea par (por ejemplo la segunda, cuarta, etc.), le quitamos 100 al principio
            else:
                line_start = (line_start[0] + 100, line_start[1])

            self.horizontal_lines.append((line_start, line_end))

        # Agregar la línea vertical extra al final de la última línea interior
        self.add_vertical_line()

    def add_vertical_line(self):
        # Calcular la última línea horizontal interior
        last_line_start, last_line_end = self.horizontal_lines[-1]
        vertical_line_start = (last_line_end[0], last_line_end[1])
        
        # La línea será de 100px y será perpendicular (por lo que tiene que ser vertical)
        vertical_line_end = (vertical_line_start[0], vertical_line_start[1] + 100)
        
        self.vertical_line = (vertical_line_start, vertical_line_end)

    def get_vertices(self):
        # Rotar el cuadrado (labor del espacio de pymunk)
        half_size = self.size // 2
        vertices = [
            (-half_size, -half_size),  # Esquina superior izquierda
            (half_size, -half_size),  # Esquina superior derecha
            (half_size, half_size),   # Esquina inferior derecha
            (-half_size, half_size)   # Esquina inferior izquierda
        ]
        # Calcular la rotación de cada vértice
        transformed_vertices = [
            (
                int(self.body.position.x + v[0] * math.cos(self.body.angle) - v[1] * math.sin(self.body.angle)),
                int(self.body.position.y + v[0] * math.sin(self.body.angle) + v[1] * math.cos(self.body.angle))
            )
            for v in vertices
        ]
        return transformed_vertices

    def rotate(self, angle):
        # Pymunk hace la rotación aquí
        self.body.angle = angle

    def draw(self, screen):
        # Dibujar el cuadrado (como un conjunto de líneas)
        vertices = self.get_vertices()
        for i in range(4):
            pygame.draw.line(screen, (0, 0, 0), vertices[i], vertices[(i+1)%4], 3)

        # Dibujar las líneas horizontales (rotadas)
        for i, line in enumerate(self.horizontal_lines):
            start, end = line
            rotated_start = (
                int(self.body.position.x + (start[0] - self.body.position.x) * math.cos(self.body.angle) - (start[1] - self.body.position.y) * math.sin(self.body.angle)),
                int(self.body.position.y + (start[0] - self.body.position.x) * math.sin(self.body.angle) + (start[1] - self.body.position.y) * math.cos(self.body.angle))
            )
            rotated_end = (
                int(self.body.position.x + (end[0] - self.body.position.x) * math.cos(self.body.angle) - (end[1] - self.body.position.y) * math.sin(self.body.angle)),
                int(self.body.position.y + (end[0] - self.body.position.x) * math.sin(self.body.angle) + (end[1] - self.body.position.y) * math.cos(self.body.angle))
            )
            pygame.draw.line(screen, (0, 0, 0), rotated_start, rotated_end, 3)

        # Dibujar la línea vertical extra (rotada)
        if self.vertical_line:
            start, end = self.vertical_line
            rotated_start = (
                int(self.body.position.x + (start[0] - self.body.position.x) * math.cos(self.body.angle) - (start[1] - self.body.position.y) * math.sin(self.body.angle)),
                int(self.body.position.y + (start[0] - self.body.position.x) * math.sin(self.body.angle) + (start[1] - self.body.position.y) * math.cos(self.body.angle))
            )
            rotated_end = (
                int(self.body.position.x + (end[0] - self.body.position.x) * math.cos(self.body.angle) - (end[1] - self.body.position.y) * math.sin(self.body.angle)),
                int(self.body.position.y + (end[0] - self.body.position.x) * math.sin(self.body.angle) + (end[1] - self.body.position.y) * math.cos(self.body.angle))
            )
            pygame.draw.line(screen, (0, 0, 0), rotated_start, rotated_end, 3)

# Función para calcular el ángulo entre el vector del meñique y el anular
def calculate_rotation_angle(landmarks):
    pinky = landmarks[17]  # Meñique
    point = landmarks[5]   # Indice

    # Calcular el vector entre el meñique y el anular
    vector_x = abs(pinky.x - point.x)
    vector_y = abs(pinky.y - point.y)

    # Calcular el ángulo con respecto al eje X
    angle = math.atan2(vector_y, vector_x)
    return angle

# Configuración de Pygame
pygame.init()
screen = pygame.display.set_mode((800, 800))  # Pantalla de 800x800
clock = pygame.time.Clock()

# Crear el objeto Laberinto
laberinto = Laberinto(center_position=(400, 400), size=600, space=pymunk.Space())

# Configuración de MediaPipe con la nueva configuración
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=get_result
)

# Función para iniciar el proceso de detección con MediaPipe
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

                # Calcular el ángulo de rotación usando los puntos del meñique y anular
                rotation_angle = calculate_rotation_angle(landmarks)

                # Aplicar la rotación al laberinto usando pymunk
                laberinto.rotate(rotation_angle)

        # Dibujar todo en la pantalla
        screen.fill((255, 255, 255))  # Fondo blanco
        laberinto.draw(screen)

        pygame.display.flip()
        clock.tick(60)

        # Mostrar el feed de la cámara con MediaPipe
        cv2.imshow('MediaPipe Hands', image)
        if cv2.waitKey(5) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
pygame.quit()
