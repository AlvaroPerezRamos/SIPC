import mediapipe as mp
from mediapipe.framework.formats import landmark_pb2
from mediapipe import solutions
import numpy as np
import cv2
import time
import pygame
import math

# Configuración de Pygame
pygame.init()
screen = pygame.display.set_mode((800, 800))  # Tamaño de pantalla 800x800
clock = pygame.time.Clock()

# Parámetros del círculo
circle_radius = 20
circle_position = [350, 150]  # Posición inicial del círculo
circle_velocity = [0, 1]  # Velocidad inicial del círculo

# Configuración de MediaPipe
model_path = 'hand_landmarker.task'

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
HandLandmarkerResult = mp.tasks.vision.HandLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode
detection_result = None

# Función para obtener resultados de MediaPipe
def get_result(result: HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global detection_result
    detection_result = result

# Función para dibujar los puntos de la mano sobre la imagen
def draw_landmarks_on_image(rgb_image, detection_result):
    hand_landmarks_list = detection_result.hand_landmarks
    annotated_image = np.copy(rgb_image)

    for idx in range(len(hand_landmarks_list)):
        hand_landmarks = hand_landmarks_list[idx]
        hand_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
        hand_landmarks_proto.landmark.extend([
            landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in hand_landmarks
        ])
        solutions.drawing_utils.draw_landmarks(  # Ahora debería funcionar
            annotated_image,
            hand_landmarks_proto,
            solutions.hands.HAND_CONNECTIONS,
            solutions.drawing_styles.get_default_hand_landmarks_style(),
            solutions.drawing_styles.get_default_hand_connections_style()
        )

    return annotated_image

# --------------------------------------------------------------
# Clase laberinto
class Laberinto:
    def __init__(self, center_position, size, horizontal_spacing=100):
        self.center_position = center_position
        self.size = size
        self.half_size = size // 2
        self.rotation_angle = 0
        self.horizontal_spacing = horizontal_spacing

    def update_rotation(self, angle):
        """Actualiza el ángulo de rotación del laberinto."""
        self.rotation_angle = angle

    def get_transformed_vertices(self):
        """Calcula los vértices del laberinto rotados."""
        vertices = [
            (-self.half_size, -self.half_size),  # Esquina superior izquierda
            (self.half_size, -self.half_size),  # Esquina superior derecha
            (self.half_size, self.half_size),   # Esquina inferior derecha
            (-self.half_size, self.half_size)   # Esquina inferior izquierda
        ]
        transformed_vertices = [
            (
                int(self.center_position[0] + v[0] * math.cos(self.rotation_angle) - v[1] * math.sin(self.rotation_angle)),
                int(self.center_position[1] + v[0] * math.sin(self.rotation_angle) + v[1] * math.cos(self.rotation_angle))
            )
            for v in vertices
        ]
        return transformed_vertices

    def draw(self, screen, circle_position):
        """Dibuja las líneas del laberinto en la pantalla."""
        transformed_vertices = self.get_transformed_vertices()
        # Dibujar las líneas del cuadrado exterior
        for i in range(4):
            pygame.draw.line(
                screen,
                (0, 0, 0),
                transformed_vertices[i],
                transformed_vertices[(i + 1) % 4],
                3
            )
        
        # Dibujar las líneas horizontales a 100 píxeles de distancia
        y_position = self.center_position[1] - self.half_size + self.horizontal_spacing
        line_index = 0  # Variable para alternar la longitud de las líneas

        while y_position < self.center_position[1] + self.half_size:
            # Calcular los puntos finales de las líneas horizontales
            start_x = self.center_position[0] - self.half_size
            end_x = self.center_position[0] + self.half_size
            start_y = y_position
            end_y = y_position

            # Alternar la longitud de las líneas
            if line_index % 2 == 0:  # Línea impar, recorta el final
                end_x -= 150
            else:  # Línea par, recorta el inicio
                start_x += 150

            # Rotar la línea horizontal alrededor del centro
            start_x_rot = (start_x - self.center_position[0]) * math.cos(self.rotation_angle) - (start_y - self.center_position[1]) * math.sin(self.rotation_angle) + self.center_position[0]
            start_y_rot = (start_x - self.center_position[0]) * math.sin(self.rotation_angle) + (start_y - self.center_position[1]) * math.cos(self.rotation_angle) + self.center_position[1]

            end_x_rot = (end_x - self.center_position[0]) * math.cos(self.rotation_angle) - (end_y - self.center_position[1]) * math.sin(self.rotation_angle) + self.center_position[0]
            end_y_rot = (end_x - self.center_position[0]) * math.sin(self.rotation_angle) + (end_y - self.center_position[1]) * math.cos(self.rotation_angle) + self.center_position[1]

            # Dibujar la línea
            pygame.draw.line(screen, (0, 0, 0), (int(start_x_rot), int(start_y_rot)), (int(end_x_rot), int(end_y_rot)), 3)

            y_position += self.horizontal_spacing  # Mover la posición para la siguiente línea
            line_index += 1  # Incrementar el índice para alternar las longitudes

        # Dibujar una línea vertical adicional
        vertical_start_x = self.center_position[0] + 150  # Coordenada X de la línea vertical
        vertical_start_y = self.center_position[1] + self.half_size - self.horizontal_spacing  # Y inicial (última línea interior)
        vertical_end_y = self.center_position[1] + self.half_size  # Y final (límite exterior)

        # Rotar los puntos de la línea vertical alrededor del centro
        start_x_rot = (vertical_start_x - self.center_position[0]) * math.cos(self.rotation_angle) - (vertical_start_y - self.center_position[1]) * math.sin(self.rotation_angle) + self.center_position[0]
        start_y_rot = (vertical_start_x - self.center_position[0]) * math.sin(self.rotation_angle) + (vertical_start_y - self.center_position[1]) * math.cos(self.rotation_angle) + self.center_position[1]

        end_x_rot = (vertical_start_x - self.center_position[0]) * math.cos(self.rotation_angle) - (vertical_end_y - self.center_position[1]) * math.sin(self.rotation_angle) + self.center_position[0]
        end_y_rot = (vertical_start_x - self.center_position[0]) * math.sin(self.rotation_angle) + (vertical_end_y - self.center_position[1]) * math.cos(self.rotation_angle) + self.center_position[1]

        # Dibujar la línea rotada
        pygame.draw.line(screen, (0, 0, 0), (int(start_x_rot), int(start_y_rot)), (int(end_x_rot), int(end_y_rot)), 3)

        # Verificar las colisiones con el círculo
        self.check_collision(circle_position, circle_radius)

    def check_collision(self, circle_pos, radius):
        """Verifica si el círculo choca con alguna de las paredes del laberinto."""
        transformed_vertices = self.get_transformed_vertices()
        edges = [
            (transformed_vertices[0], transformed_vertices[1]),  # Línea superior
            (transformed_vertices[1], transformed_vertices[2]),  # Línea derecha
            (transformed_vertices[2], transformed_vertices[3]),  # Línea inferior
            (transformed_vertices[3], transformed_vertices[0])   # Línea izquierda
        ]
        
        # Comprobar colisión con las líneas horizontales
        y_position = self.center_position[1] - self.half_size + self.horizontal_spacing
        line_index = 0

        while y_position < self.center_position[1] + self.half_size:
            # Calcular los puntos finales de las líneas horizontales
            start_x = self.center_position[0] - self.half_size
            end_x = self.center_position[0] + self.half_size
            start_y = y_position
            end_y = y_position

            # Alternar la longitud de las líneas
            if line_index % 2 == 0:  # Línea impar, recorta el final
                end_x -= 150
            else:  # Línea par, recorta el inicio
                start_x += 150

            # Rotar la línea horizontal alrededor del centro
            start_x_rot = (start_x - self.center_position[0]) * math.cos(self.rotation_angle) - (start_y - self.center_position[1]) * math.sin(self.rotation_angle) + self.center_position[0]
            start_y_rot = (start_x - self.center_position[0]) * math.sin(self.rotation_angle) + (start_y - self.center_position[1]) * math.cos(self.rotation_angle) + self.center_position[1]

            end_x_rot = (end_x - self.center_position[0]) * math.cos(self.rotation_angle) - (end_y - self.center_position[1]) * math.sin(self.rotation_angle) + self.center_position[0]
            end_y_rot = (end_x - self.center_position[0]) * math.sin(self.rotation_angle) + (end_y - self.center_position[1]) * math.cos(self.rotation_angle) + self.center_position[1]

            edges.append(((start_x_rot, start_y_rot), (end_x_rot, end_y_rot)))
            y_position += self.horizontal_spacing
            line_index += 1

        # Verificar colisión con la nueva línea vertical
        vertical_start_x = self.center_position[0] + 150
        vertical_start_y = self.center_position[1] + self.half_size - self.horizontal_spacing
        vertical_end_y = self.center_position[1] + self.half_size

        # Rotar los puntos de la línea vertical alrededor del centro
        start_x_rot = (vertical_start_x - self.center_position[0]) * math.cos(self.rotation_angle) - (vertical_start_y - self.center_position[1]) * math.sin(self.rotation_angle) + self.center_position[0]
        start_y_rot = (vertical_start_x - self.center_position[0]) * math.sin(self.rotation_angle) + (vertical_start_y - self.center_position[1]) * math.cos(self.rotation_angle) + self.center_position[1]

        end_x_rot = (vertical_start_x - self.center_position[0]) * math.cos(self.rotation_angle) - (vertical_end_y - self.center_position[1]) * math.sin(self.rotation_angle) + self.center_position[0]
        end_y_rot = (vertical_start_x - self.center_position[0]) * math.sin(self.rotation_angle) + (vertical_end_y - self.center_position[1]) * math.cos(self.rotation_angle) + self.center_position[1]

        edges.append(((start_x_rot, start_y_rot), (end_x_rot, end_y_rot)))

        for edge in edges:
            p1, p2 = edge
            distance = point_to_segment_distance(circle_pos, p1, p2)
            if distance <= radius:
                return edge  # Retornar la pared con la que colisiona
        return None

# Función auxiliar para calcular la distancia de un punto a un segmento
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

def handle_labyrinth_walls_collisions(circle_position, circle_velocity, laberinto):
    """
    Función que maneja las colisiones del círculo con las paredes exteriores del laberinto.
    Evita que el círculo atraviese cualquier pared del laberinto.
    """
    # Colisión con la pared izquierda
    if circle_position[0] - circle_radius < laberinto.center_position[0] - laberinto.half_size:
        circle_position[0] = laberinto.center_position[0] - laberinto.half_size + circle_radius
        circle_velocity[0] = 0  # Detener el movimiento horizontal

    # Colisión con la pared derecha
    elif circle_position[0] + circle_radius > laberinto.center_position[0] + laberinto.half_size:
        circle_position[0] = laberinto.center_position[0] + laberinto.half_size - circle_radius
        circle_velocity[0] = 0  # Detener el movimiento horizontal

    # Colisión con la pared superior
    if circle_position[1] - circle_radius < laberinto.center_position[1] - laberinto.half_size:
        circle_position[1] = laberinto.center_position[1] - laberinto.half_size + circle_radius
        circle_velocity[1] = 0  # Detener el movimiento vertical

    # Colisión con la pared inferior
    elif circle_position[1] + circle_radius > laberinto.center_position[1] + laberinto.half_size:
        circle_position[1] = laberinto.center_position[1] + laberinto.half_size - circle_radius
        circle_velocity[1] = 0  # Detener el movimiento vertical


# --------------------------------------------------------------
# Configuración de MediaPipe y Pygame
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=get_result
)

with HandLandmarker.create_from_options(options) as landmarker:
    cap = cv2.VideoCapture(0)
    running = True
    laberinto = Laberinto(center_position=(400, 400), size=600)

    gravity = 1  # Gravedad (ajustar según sea necesario)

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
                pinky = landmarks[17]
                point = landmarks[5]
                rotation_angle = math.atan2(pinky.y - point.y, pinky.x - point.x)
                laberinto.update_rotation(rotation_angle)

        circle_velocity[1] += gravity  # Aumentar la velocidad en el eje Y debido a la gravedad

        # Actualizar la posición del círculo
        circle_position[0] += circle_velocity[0]
        circle_position[1] += circle_velocity[1]

        # Llamar a la función que maneja las colisiones con las paredes exteriores del laberinto
        handle_labyrinth_walls_collisions(circle_position, circle_velocity, laberinto)

        collision_strength = 0.5  # Este valor ajusta la fuerza de las colisiones
        # Detectar colisiones del círculo con las paredes
        collision_edge = laberinto.check_collision(circle_position, circle_radius)
        if collision_edge:
            p1, p2 = collision_edge
            normal = (p2[1] - p1[1], p1[0] - p2[0])  # Vector normal
            normal_mag = math.sqrt(normal[0]**2 + normal[1]**2)
            normal = (normal[0] / normal_mag, normal[1] / normal_mag)  # Normalizar
            dot_product = circle_velocity[0] * normal[0] + circle_velocity[1] * normal[1]
            circle_velocity[0] -= collision_strength * 2 * dot_product * normal[0]
            circle_velocity[1] -= collision_strength * 2 * dot_product * normal[1]
            # Corregir la posición del círculo para evitar que atraviese la pared
            # Calcular la distancia que debe retroceder el círculo para quedar en la posición correcta
            penetration_depth = circle_radius - point_to_segment_distance(circle_position, p1, p2)
            
            # Retroceder la posición del círculo a lo largo de la normal para evitar que atraviese la pared
            circle_position[0] += penetration_depth * normal[0]
            circle_position[1] += penetration_depth * normal[1]

        # Dibujar todo en la pantalla
        screen.fill((255, 255, 255))  # Fondo blanco
        laberinto.draw(screen, circle_position)  # Dibujar el laberinto con circle_position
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
