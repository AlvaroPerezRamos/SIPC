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

# Función para calcular el vector de movimiento basado en los puntos de la mano
def calculate_movement_vector(landmarks):
    if len(landmarks) >= 9:
        wrist = landmarks[0]  # Muñeca
        index_finger = landmarks[8]  # Punta del índice

        dx = index_finger.x - wrist.x
        dy = index_finger.y - wrist.y

        return dx, dy
    return 0, 0

# Generar laberinto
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

# Dibujar laberinto
def draw_maze(screen, maze, offset_x, offset_y):
    for y, row in enumerate(maze):
        for x, cell in enumerate(row):
            px, py = x * cell_size + offset_x, y * cell_size + offset_y
            if cell[0]:  # Pared superior
                pygame.draw.line(screen, (0, 0, 0), (px, py), (px + cell_size, py), 2)
            if cell[1]:  # Pared derecha
                pygame.draw.line(screen, (0, 0, 0), (px + cell_size, py), (px + cell_size, py + cell_size), 2)
            if cell[2]:  # Pared inferior
                pygame.draw.line(screen, (0, 0, 0), (px, py + cell_size), (px + cell_size, py + cell_size), 2)
            if cell[3]:  # Pared izquierda
                pygame.draw.line(screen, (0, 0, 0), (px, py), (px, py + cell_size), 2)

    # Dibujar el inicio (verde)
    pygame.draw.rect(screen, (0, 255, 0), (offset_x, offset_y, cell_size, cell_size))

    # Dibujar el final (rojo)
    pygame.draw.rect(
        screen,
        (255, 0, 0),
        (offset_x + (maze_width - 1) * cell_size, offset_y + (maze_height - 1) * cell_size, cell_size, cell_size)
    )

# Configuración de Pygame
pygame.init()
ancho, alto = 1600, 800
screen = pygame.display.set_mode((ancho, alto))
clock = pygame.time.Clock()

# Parámetros del laberinto
maze_width, maze_height = 40, 40  # Número de celdas
cell_size = 20  # Tamaño de cada celda
circle_radius = cell_size // 2 - 2  # Radio de la bola
circle_position = [cell_size // 2, cell_size // 2]  # Posición inicial de la bola
offset_x = (ancho - maze_width * cell_size) // 2
offset_y = (alto - maze_height * cell_size) // 2
maze = generate_maze(maze_width, maze_height)

# Configuración de MediaPipe
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=get_result
)

# Iniciar MediaPipe y Pygame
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

        # Procesar la imagen con MediaPipe
        image = cv2.flip(image, 1)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
        frame_timestamp_ms = int(time.time() * 1000)
        landmarker.detect_async(mp_image, frame_timestamp_ms)

        if detection_result is not None and len(detection_result.hand_landmarks) > 0:
            landmarks = detection_result.hand_landmarks[0]
            dx, dy = calculate_movement_vector(landmarks)

            # Escalar el movimiento y actualizar el offset del laberinto
            offset_x -= int(dx * 10)
            offset_y -= int(dy * 10)

            # Limitar el desplazamiento para no salir del área visible
            max_offset_x = 0
            max_offset_y = 0
            min_offset_x = ancho - maze_width * cell_size
            min_offset_y = alto - maze_height * cell_size

            offset_x = max(min_offset_x, min(offset_x, max_offset_x))
            offset_y = max(min_offset_y, min(offset_y, max_offset_y))

        # Dibujar todo
        screen.fill((255, 255, 255))
        draw_maze(screen, maze, offset_x, offset_y)
        pygame.draw.circle(screen, (0, 0, 255), [circle_position[0] + ancho // 2, circle_position[1] + alto // 2], circle_radius)

        pygame.display.flip()
        clock.tick(30)

    cap.release()
    cv2.destroyAllWindows()
pygame.quit()
