import pygame
import random
import math
import cv2
import time
import mediapipe as mp
import numpy as np

# Configuración del modelo de MediaPipe
model_path = 'hand_landmarker.task'

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
HandLandmarkerResult = mp.tasks.vision.HandLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode
detection_result = None

# Funciones auxiliares

def get_result(result: HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global detection_result
    detection_result = result

# Función para calcular el ángulo entre el vector del meñique y el indice
def calculate_rotation_angle(landmarks):
    pinky = landmarks[17]  # Meñique
    point = landmarks[5]   # Indice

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

def draw_landmarks_on_image(rgb_image, detection_result):
    annotated_image = np.copy(rgb_image)

    for hand_landmarks in detection_result.hand_landmarks:
        for landmark in hand_landmarks:
            x = int(landmark.x * annotated_image.shape[1])
            y = int(landmark.y * annotated_image.shape[0])
            cv2.circle(annotated_image, (x, y), 5, (0, 255, 0), -1)

        for connection in mp.solutions.hands.HAND_CONNECTIONS:
            start_idx, end_idx = connection
            start = hand_landmarks[start_idx]
            end = hand_landmarks[end_idx]
            start_point = (int(start.x * annotated_image.shape[1]), int(start.y * annotated_image.shape[0]))
            end_point = (int(end.x * annotated_image.shape[1]), int(end.y * annotated_image.shape[0]))
            cv2.line(annotated_image, start_point, end_point, (255, 0, 0), 2)

    return annotated_image

# Clase Ball para manejar la pelota
class Ball:
    def __init__(self, x, y, radius):
        self.x = x
        self.y = y
        self.radius = radius
        self.velocity = [0, 0]
        self.gravity = 0.5
        self.friction = 1

    def move(self, walls, gravity_angle):
        self.velocity[0] += self.gravity * math.sin(gravity_angle)
        self.velocity[1] += self.gravity * math.cos(gravity_angle)

        self.velocity[0] *= self.friction
        self.velocity[1] *= self.friction

        new_x = self.x + self.velocity[0]
        new_y = self.y + self.velocity[1]

        for wall in walls:
            if self.collides_with_wall((new_x, new_y), wall):
                if self.collides_with_wall((new_x, self.y), wall):
                    self.velocity[0] = 0
                if self.collides_with_wall((self.x, new_y), wall):
                    self.velocity[1] = 0
                return

        self.x = new_x
        self.y = new_y

    def collides_with_wall(self, new_position, wall):
        px, py = new_position
        ax, ay = wall[0]
        bx, by = wall[1]

        wall_length = math.hypot(bx - ax, by - ay)
        if wall_length == 0:
            return False

        t = max(0, min(1, ((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / (wall_length ** 2)))
        nearest_x = ax + t * (bx - ax)
        nearest_y = ay + t * (by - ay)

        distance = math.hypot(px - nearest_x, py - nearest_y)
        return distance <= self.radius

    def rotate_with_maze(self, cx, cy, cos_theta, sin_theta):
        translated_x = self.x - cx
        translated_y = self.y - cy
        rotated_x = translated_x * cos_theta - translated_y * sin_theta
        rotated_y = translated_x * sin_theta + translated_y * cos_theta
        self.x = rotated_x + cx
        self.y = rotated_y + cy

    def draw(self, screen):
        pygame.draw.circle(screen, (0, 0, 255), (int(self.x), int(self.y)), self.radius)

# Clase Laberinto
class Laberinto:
    def __init__(self, maze_data, cell_size, offset_x, offset_y):
        self.maze_data = maze_data
        self.cell_size = cell_size
        self.offset_x = offset_x
        self.offset_y = offset_y
        self.rotation_angle = 0
        self.walls = []
        self.start = (offset_x + cell_size // 2, offset_y + cell_size // 2)
        self.end = (
            offset_x + (len(maze_data[0]) - 1) * cell_size + cell_size // 2,
            offset_y + (len(maze_data) - 1) * cell_size + cell_size // 2
        )
        self.create_walls()

    def create_walls(self):
        self.walls.clear()
        for y, row in enumerate(self.maze_data):
            for x, cell in enumerate(row):
                px, py = x * self.cell_size + self.offset_x, y * self.cell_size + self.offset_y
                if cell[0]:
                    self.walls.append(((px, py), (px + self.cell_size, py)))
                if cell[1]:
                    self.walls.append(((px + self.cell_size, py), (px + self.cell_size, py + self.cell_size)))
                if cell[2]:
                    self.walls.append(((px + self.cell_size, py + self.cell_size), (px, py + self.cell_size)))
                if cell[3]:
                    self.walls.append(((px, py + self.cell_size), (px, py)))

    # Rotar las paredes del laberinto
    def rotate(self):
        cx = self.offset_x + len(self.maze_data[0]) * self.cell_size / 2
        cy = self.offset_y + len(self.maze_data) * self.cell_size / 2
        cos_theta = math.cos(self.rotation_angle)
        sin_theta = math.sin(self.rotation_angle)

        def rotate_point(point):
            px, py = point
            translated_x = px - cx
            translated_y = py - cy
            rotated_x = translated_x * cos_theta - translated_y * sin_theta
            rotated_y = translated_x * sin_theta + translated_y * cos_theta
            return rotated_x + cx, rotated_y + cy

        self.walls = [(rotate_point(wall[0]), rotate_point(wall[1])) for wall in self.walls]
        self.start = rotate_point(self.start)
        self.end = rotate_point(self.end)

    def draw(self, screen):
        pygame.draw.circle(screen, (0, 255, 0), (int(self.start[0]), int(self.start[1])), self.cell_size // 2)
        pygame.draw.circle(screen, (255, 0, 0), (int(self.end[0]), int(self.end[1])), self.cell_size // 2)

        for wall in self.walls:
            pygame.draw.line(screen, (0, 0, 0), wall[0], wall[1], 2)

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
                if dx == -1:
                    maze[y][x][3], maze[ny][nx][1] = False, False
                elif dx == 1:
                    maze[y][x][1], maze[ny][nx][3] = False, False
                elif dy == -1:
                    maze[y][x][0], maze[ny][nx][2] = False, False
                elif dy == 1:
                    maze[y][x][2], maze[ny][nx][0] = False, False
                carve_passages(nx, ny)

    carve_passages(0, 0)
    return maze

def show_menu():
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("Configuración del Laberinto")
    font = pygame.font.Font(None, 36)
    clock = pygame.time.Clock()

    # Variables del menú
    width, height = 20, 20  # Número inicial de celdas
    cell_size = 30          # Tamaño inicial de celda
    running = True

    while running:
        screen.fill((255, 255, 255))

        # Títulos
        title_text = font.render("Configuración del Laberinto", True, (0, 0, 0))
        screen.blit(title_text, (SCREEN_WIDTH // 2 - title_text.get_width() // 2, 50))

        # Mostrar valores actuales
        width_text = font.render(f"Celdas (Ancho): {width}", True, (0, 0, 0))
        height_text = font.render(f"Celdas (Alto): {height}", True, (0, 0, 0))
        cell_size_text = font.render(f"Tamaño de Celda: {cell_size}", True, (0, 0, 0))

        screen.blit(width_text, (50, 150))
        screen.blit(height_text, (50, 200))
        screen.blit(cell_size_text, (50, 250))

        # Instrucciones
        instructions = [
            "Usa las teclas:",
            "W/S para aumentar/disminuir celdas de ancho",
            "A/D para aumentar/disminuir celdas de alto",
            "+/- para aumentar/disminuir el tamaño de celda",
            "Enter para confirmar",
            "Esc para salir",
        ]

        for i, text in enumerate(instructions):
            instruction_text = font.render(text, True, (0, 0, 0))
            screen.blit(instruction_text, (50, 350 + i * 30))

        # Verificar si las dimensiones son válidas
        # Si el ancho*cell_size o el alto*cell_size superan el tamaño de la pantalla, mostrar error
        if width * cell_size > SCREEN_WIDTH or height * cell_size > SCREEN_HEIGHT:
            error_text = font.render("El laberinto supera el tamaño permitido. Reduce dimensiones.", True, (255, 0, 0))
            screen.blit(error_text, (50, 550))

        pygame.display.flip()

        # Manejar eventos
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_RETURN:
                    return width, height, cell_size
                elif event.key == pygame.K_w:
                    width = min(width + 1, 40)
                elif event.key == pygame.K_s:
                    width = max(width - 1, 1)
                elif event.key == pygame.K_a:
                    height = min(height + 1, 40)
                elif event.key == pygame.K_d:
                    height = max(height - 1, 1)
                elif event.key == pygame.K_PLUS or event.key == pygame.K_KP_PLUS:
                    cell_size = min(cell_size + 1, 40)
                elif event.key == pygame.K_MINUS or event.key == pygame.K_KP_MINUS:
                    cell_size = max(cell_size - 1, 15)

        clock.tick(30)

def end_menu(start_time):
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    font = pygame.font.Font(None, 36)
    screen.fill((255, 255, 255))
    elapsed_time = time.time() - start_time
    pygame.display.set_caption(f"¡Felicidades! Completaste el laberinto en {elapsed_time:.2f} segundos.")
    while True:
        # Títulos
        title_text = font.render("¡Felicidades! Completaste el laberinto.", True, (0, 0, 0))
        screen.blit(title_text, (SCREEN_WIDTH // 2 - title_text.get_width() // 2, 50))

        time_text = font.render(f"Tiempo: {elapsed_time:.2f} segundos", True, (0, 0, 0))
        screen.blit(time_text, (SCREEN_WIDTH // 2 - time_text.get_width() // 2, 150))

        # Instrucciones
        instructions = [
            "Presiona Enter para jugar de nuevo",
            "Presiona Esc para salir",
        ]

        for i, text in enumerate(instructions):
            instruction_text = font.render(text, True, (0, 0, 0))
            screen.blit(instruction_text, (SCREEN_WIDTH // 2 - instruction_text.get_width() // 2, 250 + i * 30))

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_RETURN:
                    return True
                if event.key == pygame.K_ESCAPE:
                    return False

        pygame.display.flip()


SCREEN_WIDTH, SCREEN_HEIGHT = 800, 800

# Configuración de Pygame
def main_game():
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    font = pygame.font.Font(None, 36)
    # Configuración inicial
    maze_width, maze_height, cell_size = show_menu()
    offset_x = (800 - maze_width * cell_size) // 2
    offset_y = (800 - maze_height * cell_size) // 2
    maze_data = generate_maze(maze_width, maze_height)

    laberinto = Laberinto(maze_data, cell_size, offset_x, offset_y)
    ball = Ball(offset_x + cell_size // 2, offset_y + cell_size // 2, cell_size // 4)

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.LIVE_STREAM,
        result_callback=get_result
    )

    start_time = time.time()

    with HandLandmarker.create_from_options(options) as landmarker:
        cap = cv2.VideoCapture(0)
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

            success, image = cap.read()
            if not success:
                print("Ignoring empty camera frame.")
                break

            image = cv2.flip(image, 1)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
            frame_timestamp_ms = int(time.time() * 1000)
            landmarker.detect_async(mp_image, frame_timestamp_ms)

            # Actualizar la rotación del laberinto
            if detection_result and detection_result.hand_landmarks:
                image = draw_landmarks_on_image(mp_image.numpy_view(), detection_result)
                if len(detection_result.hand_landmarks) > 0:
                    landmarks = detection_result.hand_landmarks[0]
                # Calcular el nuevo ángulo basado en la posición de la mano
                new_rotation_angle = calculate_rotation_angle(detection_result.hand_landmarks[0])
                # Limitar el ángulo acumulado para evitar rotaciones excesivas
                laberinto.rotation_angle = max(min(new_rotation_angle, math.pi / 4), -math.pi / 4)
                # Aplicar la rotación al laberinto
                laberinto.rotate()
                # La palota sigue la rotación del laberinto
                ball.rotate_with_maze(offset_x + maze_width * cell_size / 2, offset_y + maze_height * cell_size / 2, math.cos(laberinto.rotation_angle), math.sin(laberinto.rotation_angle))
            
            ball.move(laberinto.walls, laberinto.rotation_angle)

            # Verificar si la pelota alcanza el punto final
            if math.hypot(ball.x - laberinto.end[0], ball.y - laberinto.end[1]) <= ball.radius:
                cap.release()
                cv2.destroyAllWindows()
                if end_menu(start_time):  # Si el usuario quiere volver a jugar
                    return main_game()  # Reiniciar el juego
                else:
                    running = False  # Salir del juego


            screen.fill((255, 255, 255))
            laberinto.draw(screen)
            ball.draw(screen)
            pygame.display.flip()

            cv2.imshow('MediaPipe Hands', image)
            if cv2.waitKey(5) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()
    pygame.quit()

main_game()

