import mediapipe as mp
import numpy as np
import cv2
import pygame
import random
import math
import time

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

# Función para calcular el ángulo entre el vector del meñique y el anular
def calculate_rotation_angle(landmarks):
    pinky = landmarks[17]  # Meñique
    point = landmarks[5]   # Indice

    # Calcular el vector entre el meñique y el anular
    if len(landmarks) >= 20:
        # diferencisr derecha e izquierda
        if pinky.x > point.x:
            vector_x = pinky.x - point.x
            vector_y = pinky.y - point.y
        else:
            vector_x = point.x - pinky.x
            vector_y = point.y - pinky.y

        # Calcular el ángulo con respecto al eje X
        angle = math.atan2(vector_y, vector_x)
        return angle
    return 0

# Función para calcular el desplazamiento vertical basado en los puntos de la mano
def calculate_vertical_shift(landmarks, screen_height):
    if len(landmarks) >= 9:
        index_finger = landmarks[8]  # Punta del índice
        pinky = landmarks[20]  # Punta del meñique

        # Promedio de las posiciones Y
        avg_y = (index_finger.y + pinky.y) / 2

        # Escalar a la altura de la pantalla
        return (avg_y - 0.5) * screen_height  # Centrado en la mitad de la pantalla
    return 0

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

# Clase Laberinto
def generate_maze(width, height):
    maze = [[[True, True, True, True] for _ in range(width)] for _ in range(height)]
    visited = [[False for _ in range(width)] for _ in range(height)]

    def carve_passages(x, y):
        visited[y][x] = True
        directions = [(0, -1), (0, 1), (-1, 0), (1, 0)]
        random.shuffle(directions)
        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and not visited[ny][nx]:
                # Eliminar paredes
                if dx == -1:  # Izquierda
                    maze[y][x][3], maze[ny][nx][1] = False, False
                elif dx == 1:  # Derecha
                    maze[y][x][1], maze[ny][nx][3] = False, False
                elif dy == -1:  # Arriba
                    maze[y][x][0], maze[ny][nx][2] = False, False
                elif dy == 1:  # Abajo
                    maze[y][x][2], maze[ny][nx][0] = False, False
                carve_passages(nx, ny)

    carve_passages(0, 0)
    return maze

class Laberinto:
    def __init__(self, maze_data, cell_size, offset_x, offset_y):
        self.maze_data = maze_data
        self.cell_size = cell_size
        self.offset_x = offset_x
        self.offset_y = offset_y
        self.rotation_angle = 0  # Ángulo inicial de rotación
        self.vertical_shift = 0  # Desplazamiento vertical

        # Posiciones iniciales y finales
        self.start_rect = pygame.Rect(self.offset_x, self.offset_y, self.cell_size, self.cell_size)
        self.end_rect = pygame.Rect(
            self.offset_x + (len(self.maze_data[0]) - 1) * self.cell_size,
            self.offset_y + (len(self.maze_data) - 1) * self.cell_size,
            self.cell_size,
            self.cell_size
        )

    def draw(self, screen):
        center_x = self.offset_x + len(self.maze_data[0]) * self.cell_size // 2
        center_y = self.offset_y + len(self.maze_data) * self.cell_size // 2 + self.vertical_shift

        for y, row in enumerate(self.maze_data):
            for x, cell in enumerate(row):
                px, py = x * self.cell_size + self.offset_x, y * self.cell_size + self.offset_y + self.vertical_shift
                corners = [
                    (px, py),
                    (px + self.cell_size, py),
                    (px + self.cell_size, py + self.cell_size),
                    (px, py + self.cell_size)
                ]

                rotated_corners = []
                for cx, cy in corners:
                    # Aplicar rotación
                    dx, dy = cx - center_x, cy - center_y
                    rotated_x = center_x + dx * math.cos(self.rotation_angle) - dy * math.sin(self.rotation_angle)
                    rotated_y = center_y + dx * math.sin(self.rotation_angle) + dy * math.cos(self.rotation_angle)
                    rotated_corners.append((rotated_x, rotated_y))

                # Dibujar las paredes del laberinto
                if cell[0]:  # Pared superior
                    pygame.draw.line(screen, (0, 0, 0), rotated_corners[0], rotated_corners[1], 2)
                if cell[1]:  # Pared derecha
                    pygame.draw.line(screen, (0, 0, 0), rotated_corners[1], rotated_corners[2], 2)
                if cell[2]:  # Pared inferior
                    pygame.draw.line(screen, (0, 0, 0), rotated_corners[2], rotated_corners[3], 2)
                if cell[3]:  # Pared izquierda
                    pygame.draw.line(screen, (0, 0, 0), rotated_corners[3], rotated_corners[0], 2)

        # Dibujar inicio y final rotados
        self.draw_rotated_rect(screen, self.start_rect, (0, 255, 0), center_x, center_y)
        self.draw_rotated_rect(screen, self.end_rect, (255, 0, 0), center_x, center_y)

    def draw_rotated_rect(self, screen, rect, color, center_x, center_y):
        corners = [
            (rect.left, rect.top + self.vertical_shift),
            (rect.right, rect.top + self.vertical_shift),
            (rect.right, rect.bottom + self.vertical_shift),
            (rect.left, rect.bottom + self.vertical_shift)
        ]

        rotated_corners = []
        for cx, cy in corners:
            dx, dy = cx - center_x, cy - center_y
            rotated_x = center_x + dx * math.cos(self.rotation_angle) - dy * math.sin(self.rotation_angle)
            rotated_y = center_y + dx * math.sin(self.rotation_angle) + dy * math.cos(self.rotation_angle)
            rotated_corners.append((rotated_x, rotated_y))

        pygame.draw.polygon(screen, color, rotated_corners)

# Configuración de Pygame
pygame.init()
ancho, alto = 1600, 800
screen = pygame.display.set_mode((ancho, alto))
clock = pygame.time.Clock()

# Parámetros del laberinto
maze_width, maze_height = 40, 40  # Número de celdas
cell_size = 20  # Tamaño de cada celda
circle_radius = cell_size // 2 - 2  # Radio de la bola
circle_position = [ancho - cell_size // 2, cell_size // 2]  # Posición fija de la bola
offset_x = (ancho - maze_width * cell_size) // 2
offset_y = (alto - maze_height * cell_size) // 2
maze_data = generate_maze(maze_width, maze_height)

# Crear laberinto
laberinto = Laberinto(maze_data, cell_size, offset_x, offset_y)

# Configuración de MediaPipe con la nueva configuración
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=get_result
)

# Función para iniciar el proceso de detección con MediaPipe
with HandLandmarker.create_from_options(options) as landmarker:
    cap = cv2.VideoCapture(0)
    # Bucle principal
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

        # Actualizar ángulo de rotación y desplazamiento vertical
        if detection_result and detection_result.hand_landmarks:
            image = draw_landmarks_on_image(mp_image.numpy_view(), detection_result)
            if len(detection_result.hand_landmarks) > 0:
                landmarks = detection_result.hand_landmarks[0]
            laberinto.rotation_angle = calculate_rotation_angle(landmarks)
            laberinto.vertical_shift = calculate_vertical_shift(landmarks, alto)

        # Dibujar en pantalla
        screen.fill((255, 255, 255))
        laberinto.draw(screen)
        pygame.display.flip()
        clock.tick(30)

        # Mostrar el feed de la cámara con MediaPipe
        cv2.imshow('MediaPipe Hands', image)
        if cv2.waitKey(5) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
pygame.quit()