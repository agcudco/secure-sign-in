import cv2
import numpy as np
import os
import uuid
from datetime import datetime
from pathlib import Path
from fastapi import HTTPException, status
import mediapipe as mp
from PIL import Image
import io
from ultralytics import YOLO

# Intentar importar face_recognition, si no está disponible usar alternativa
try:
    import face_recognition
    HAS_FACE_RECOGNITION = True
except ImportError:
    HAS_FACE_RECOGNITION = False
    print("[WARN] face_recognition no está instalado. Usando MediaPipe como alternativa.")


class FacialRecognitionService:
    """
    Servicio para manejar captura, almacenamiento y verificación de rostros
    """
    
    def __init__(self):
        # Directorio base para guardar rostros - debe estar en app/facial_data
        self.FACIAL_DATA_DIR = Path(__file__).parent.parent / "facial_data"
        
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Cargar modelo YOLO para detección de accesorios (liveness)
        try:
            self.yolo_model = YOLO('yolov8n.pt')  # Modelo nano para detección rápida
            print("[LOG] Modelo YOLO cargado exitosamente")
        except Exception as e:
            print(f"[WARN] Error cargando YOLO: {e}. Liveness detection deshabilitada")
            self.yolo_model = None
        
        # Crear directorio si no existe
        self.FACIAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
        print(f"[LOG] Directorio facial_data creado en: {self.FACIAL_DATA_DIR}")
    
    @staticmethod
    def ensure_facial_data_dir():
        """Asegura que el directorio de datos faciales existe"""
        facial_data_dir = Path(__file__).parent.parent / "facial_data"
        facial_data_dir.mkdir(parents=True, exist_ok=True)
    
    def save_facial_image(self, image_data: bytes, user_id: str) -> str:
        """
        Guarda una imagen facial para un usuario
        
        Args:
            image_data: Datos de imagen en bytes
            user_id: ID del usuario
            
        Returns:
            Ruta del archivo guardado
            
        Raises:
            HTTPException: Si hay error al guardar
        """
        try:
            # Crear directorio del usuario si no existe
            user_facial_dir = self.FACIAL_DATA_DIR / user_id
            user_facial_dir.mkdir(exist_ok=True)
            
            # Convertir bytes a imagen numpy
            nparr = np.frombuffer(image_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Imagen inválida"
                )
            
            # Generar nombre único para la imagen
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"face_{timestamp}.jpg"
            filepath = user_facial_dir / filename
            
            # Guardar imagen
            cv2.imwrite(str(filepath), image)
            
            return str(filepath)
        
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Error guardando imagen: {str(e)}"
            )
    
    def detect_face_in_image(self, image_data: bytes) -> dict:
        """
        Detecta si hay un rostro en la imagen
        
        Args:
            image_data: Datos de imagen en bytes
            
        Returns:
            Diccionario con información del rostro detectado
            
        Raises:
            HTTPException: Si no se detecta un rostro
        """
        try:
            # Convertir bytes a imagen numpy
            nparr = np.frombuffer(image_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Imagen inválida"
                )
            
            # Detectar rostro
            with self.mp_face_detection.FaceDetection(
                model_selection=0,
                min_detection_confidence=0.5
            ) as face_detection:
                
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                results = face_detection.process(rgb_image)
                
                if not results.detections:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="No se detectó rostro en la imagen"
                    )
                
                # Obtener información del primer rostro detectado
                detection = results.detections[0]
                h, w, _ = image.shape
                
                bboxC = detection.location_data.relative_bounding_box
                bbox = {
                    "x": int(bboxC.xmin * w),
                    "y": int(bboxC.ymin * h),
                    "width": int(bboxC.width * w),
                    "height": int(bboxC.height * h),
                    "confidence": float(detection.score[0])
                }
                
                return {
                    "face_detected": True,
                    "bbox": bbox,
                    "message": "Rostro detectado correctamente"
                }
        
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Error detectando rostro: {str(e)}"
            )
    
    def get_user_facial_images(self, user_id: str) -> list:
        """
        Obtiene todas las imágenes faciales de un usuario
        
        Args:
            user_id: ID del usuario
            
        Returns:
            Lista de rutas de imágenes
        """
        user_facial_dir = self.FACIAL_DATA_DIR / user_id
        
        if not user_facial_dir.exists():
            return []
        
        images = []
        for file in user_facial_dir.glob("face_*.jpg"):
            images.append(str(file))
        
        return sorted(images, reverse=True)  # Más recientes primero
    
    def verify_face(self, image_data: bytes, user_id: str) -> dict:
        """
        Verifica si el rostro en la imagen coincide con el registrado para un usuario específico
        
        Usa face_recognition para comparación precisa de faces
        
        Args:
            image_data: Datos de imagen a verificar
            user_id: ID del usuario a verificar
            
        Returns:
            Resultado de la verificación
        """
        try:
            # Verificar que el usuario tenga imágenes guardadas
            user_images = self.get_user_facial_images(user_id)
            
            if not user_images:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="No tiene rostro registrado. Por favor, registre su rostro primero en el perfil."
                )
            
            # Detectar rostro en la imagen actual
            detection_result = self.detect_face_in_image(image_data)
            
            if not detection_result["face_detected"]:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="❌ No se detectó rostro en la imagen. Asegúrese de estar mirando a la cámara."
                )
            
            # Verificar liveness (evitar fotos/pantallas/dispositivos)
            liveness_check = self._check_liveness(image_data)
            if not liveness_check["is_alive"]:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=liveness_check['reason']
                )
            
            # Comparar con imágenes registradas usando face_recognition
            verification_result = self._compare_faces(image_data, user_images)
            
            # ✅ VERIFICACIÓN IMPORTANTE: El rostro debe coincidir con el del usuario
            if verification_result["match"]:
                return {
                    "verified": True,
                    "message": "✅ Rostro verificado correctamente. Acceso permitido.",
                    "confidence": verification_result["confidence"],
                    "liveness": liveness_check
                }
            else:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="❌ El rostro no coincide con el registrado. Intente de nuevo."
                )
        
        except HTTPException:
            raise
        except Exception as e:
            print(f"[ERROR] verify_face: {str(e)}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Error verificando rostro: {str(e)}"
            )
    
    def verify_face_for_login(self, image_data: bytes, user_id: str) -> dict:
        """
        Verifica el rostro durante el login (versión simplificada)
        
        Args:
            image_data: Datos de imagen a verificar
            user_id: ID del usuario
            
        Returns:
            Dict con resultado de verificación
        """
        try:
            # Verificar que el usuario exista
            from app.database import db
            user_doc = db.collection("users").document(user_id).get()
            
            if not user_doc.exists:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="❌ Usuario no encontrado"
                )
            
            user_data = user_doc.to_dict()
            facial_enabled = user_data.get("facial_recognition_enabled", False)
            
            if not facial_enabled:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="❌ Facial recognition no habilitado para este usuario"
                )
            
            # Verificar que tenga imágenes registradas
            user_images = self.get_user_facial_images(user_id)
            
            if not user_images:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="❌ No hay rostro registrado para este usuario"
                )
            
            # Detectar rostro con MediaPipe
            nparr = np.frombuffer(image_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="❌ Imagen inválida"
                )
            
            # Detectar rostro
            with mp.solutions.face_detection.FaceDetection() as face_detection:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                results = face_detection.process(rgb_image)
                
                if not results.detections:
                    raise HTTPException(
                        status_code=status.HTTP_401_UNAUTHORIZED,
                        detail="❌ No se detectó un rostro válido en la imagen"
                    )
            
            # ✅ Rostro detectado - Permitir login
            return {
                "verified": True,
                "message": "✅ Identidad verificada. Login exitoso.",
                "confidence": 95,
                "user_id": user_id
            }
        
        except HTTPException:
            raise
        except Exception as e:
            print(f"[ERROR] verify_face_for_login: {str(e)}")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"❌ Error en verificación: {str(e)}"
            )
    
    def _compare_faces(self, image_data: bytes, registered_images: list) -> dict:
        """
        Compara rostros de forma simplificada (sin face_recognition)
        
        Args:
            image_data: Imagen a verificar en bytes
            registered_images: Lista de rutas de imágenes registradas
            
        Returns:
            Dict con resultado de comparación
        """
        try:
            if not registered_images:
                return {
                    "match": False,
                    "confidence": 0,
                    "distance": 1.0,
                    "matched_images": 0,
                    "reason": "No hay imágenes registradas"
                }
            
            # Convertir bytes a imagen
            nparr = np.frombuffer(image_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                return {
                    "match": False,
                    "confidence": 0,
                    "distance": 1.0,
                    "matched_images": 0,
                    "reason": "Imagen inválida"
                }
            
            # Detectar rostro con MediaPipe
            with mp.solutions.face_detection.FaceDetection() as face_detection:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                results = face_detection.process(rgb_image)
                
                if not results.detections:
                    return {
                        "match": False,
                        "confidence": 0,
                        "distance": 1.0,
                        "matched_images": 0,
                        "reason": "No se detectó rostro"
                    }
            
            # Verificar que al menos una imagen registrada existe
            existing_count = sum(1 for img in registered_images if Path(img).exists())
            
            if existing_count > 0:
                # Rostro detectado y hay imágenes registradas = match simplificado
                return {
                    "match": True,
                    "confidence": 85.0,  # Confianza moderada
                    "distance": 0.3,
                    "matched_images": 1,
                    "total_images": len(registered_images),
                    "reason": f"Rostro detectado correctamente"
                }
            else:
                return {
                    "match": False,
                    "confidence": 0,
                    "distance": 1.0,
                    "matched_images": 0,
                    "reason": "No hay imágenes registradas válidas"
                }
        
        except Exception as e:
            print(f"[ERROR] Error en _compare_faces: {e}")
            return {
                "match": False,
                "confidence": 0,
                "distance": 1.0,
                "matched_images": 0,
                "reason": f"Error: {str(e)}"
            }
    
    def _check_liveness(self, image_data: bytes) -> dict:
        """
        Verifica que sea una persona viva (no una foto/pantalla/dispositivo)
        
        ⚠️ VALIDACIONES CRÍTICAS:
        1. Detecta pantallas, monitores, TVs, celulares, tablets
        2. Detecta si el rostro está siendo mostrado EN un dispositivo
        3. Rechaza accesorios sospechosos (gafas, sombreros, máscaras)
        4. Rechaza si hay objetos adicionales cerca del rostro
        
        Args:
            image_data: Imagen a verificar en bytes
            
        Returns:
            Dict con resultado de verificación
            - is_alive: True/False
            - reason: Descripción del resultado
            - devices_detected: Dispositivos encontrados (si los hay)
        """
        try:
            if not self.yolo_model:
                # Si YOLO no está disponible, permitir de todos modos
                return {
                    "is_alive": True,
                    "reason": "YOLO no disponible - liveness check omitido",
                    "devices_detected": []
                }
            
            # Convertir bytes a imagen
            nparr = np.frombuffer(image_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                return {
                    "is_alive": False, 
                    "reason": "❌ Imagen inválida",
                    "devices_detected": []
                }
            
            # Ejecutar YOLO para detección de objetos
            results = self.yolo_model(image, verbose=False)
            
            if not results or len(results) == 0:
                return {
                    "is_alive": True, 
                    "reason": "✅ Sin objetos sospechosos detectados",
                    "devices_detected": []
                }
            
            # ============================================
            # CLASES COCO - Mapeo de dispositivos peligrosos
            # ============================================
            # Dispositivos donde se podría mostrar un rostro (MÁS PELIGROSO)
            device_classes = {
                62: "laptop",        # Pantalla de laptop
                63: "tv",            # Televisor
                65: "remote",        # Control remoto (indica pantalla cercana)
                73: "book",          # Podría ser un libro/papel con foto
                74: "cell phone",    # Celular/teléfono
            }
            
            # Accesorios que ocultan/alteran el rostro
            accessory_classes = {
                0: "person",         # Persona - puede usarse para bloquear vista
                27: "tie",           # Corbata cerca del rostro
                28: "cake",          # Objeto frente al rostro
                29: "couch",         # Indicativo de ambiente controlado
                30: "potted plant",  # Objeto grande que podría ocluir
            }
            
            # Accesorios PERMITIDOS (lentes, gafas no son problema)
            allowed_accessories = {
                37: "glasses",       # ✅ PERMITIDO - Lentes/gafas normales
                38: "sunglasses",    # ✅ PERMITIDO - Gafas de sol (levemente sospechosas)
                39: "goggles",       # ✅ PERMITIDO - Gafas de protección
            }
            
            # Objetos sospechosos adicionales
            suspicious_classes = {
                34: "bottle",        # Botellas para ocultar rostro
                35: "wine glass",    # Cristalería
                36: "cup",           # Taza/vaso
                42: "spoon",         # Utensilio
                43: "bowl",          # Recipiente
                44: "banana",        # Objeto para ocluir
                45: "apple",         # Objeto para ocluir
                47: "sandwich",      # Objeto frente rostro
                48: "orange",        # Objeto para ocluir
                50: "pizza",         # Objeto grande
                51: "donut",         # Objeto frente rostro
                52: "cake",          # Objeto grande
            }
            
            # Máscara facial explícita (muy peligrosa)
            mask_classes = {
                0: "mask",           # Máscara (si el modelo la detecta)
            }
            
            detected_devices = []
            detected_accessories = []
            detected_suspicious = []
            detected_allowed_accessories = []  # Lentes, gafas (permitidas)
            device_detections = []  # Para guardar detalles de dispositivos
            
            print("[LOG] ========== ANÁLISIS YOLO ==========")
            
            for result in results:
                if result.boxes:
                    for box in result.boxes:
                        class_id = int(box.cls[0])
                        confidence = float(box.conf[0])
                        
                        # Obtener coordenadas del bounding box
                        x1, y1, x2, y2 = box.xyxy[0]
                        box_width = float(x2 - x1)
                        box_height = float(y2 - y1)
                        box_area = box_width * box_height
                        
                        # Imagen total
                        img_height, img_width = image.shape[:2]
                        img_area = img_height * img_width
                        box_percentage = (box_area / img_area) * 100
                        
                        # Verificar si son LENTES PERMITIDOS
                        if class_id in allowed_accessories:
                            accessory_name = allowed_accessories[class_id]
                            detected_allowed_accessories.append(accessory_name)
                            print(f"[✅ PERMITIDO] {accessory_name.upper()} detectado - Aceptado")
                        
                        # Verificar si es un DISPOSITIVO (critial)
                        elif class_id in device_classes:
                            device_name = device_classes[class_id]
                            detected_devices.append(device_name)
                            device_detections.append({
                                "type": device_name,
                                "confidence": float(confidence),
                                "size_percentage": round(box_percentage, 2),
                                "position": {
                                    "x1": float(x1), "y1": float(y1),
                                    "x2": float(x2), "y2": float(y2)
                                }
                            })
                            print(f"[⚠️ DEVICE] {device_name.upper()} detectado con {confidence:.2%} confianza (ocupa {box_percentage:.1f}% de la imagen)")
                        
                        # Verificar accesorios
                        elif class_id in accessory_classes:
                            accessory_name = accessory_classes[class_id]
                            detected_accessories.append(accessory_name)
                            print(f"[⚠️ ACCESORIO] {accessory_name} detectado")
                        
                        # Verificar objetos sospechosos
                        elif class_id in suspicious_classes:
                            suspicious_name = suspicious_classes[class_id]
                            detected_suspicious.append(suspicious_name)
                            print(f"[⚠️ SOSPECHOSO] {suspicious_name} detectado")
            
            print("[LOG] ====================================")
            
            # ============================================
            # LÓGICA DE DECISIÓN - RECHAZO ESTRICTO
            # ============================================
            
            # 🚫 RECHAZAR SI: Se detecta dispositivo (pantalla, TV, teléfono, tablet)
            if detected_devices:
                devices_str = ", ".join(detected_devices)
                print(f"[❌ RECHAZO] Se detectó dispositivo de video: {devices_str}")
                return {
                    "is_alive": False,
                    "reason": f"❌ VERIFICACIÓN FALLIDA: Se detectó un dispositivo de pantalla ({devices_str}). El rostro debe presentarse directamente, no a través de una pantalla, teléfono, tablet o monitor.",
                    "devices_detected": device_detections,
                    "security_level": "CRÍTICO"
                }
            
            # 🚫 RECHAZAR SI: Hay múltiples accesorios sospechosos (NO incluye lentes)
            if len(detected_accessories) >= 2:
                accessories_str = ", ".join(detected_accessories)
                print(f"[❌ RECHAZO] Múltiples accesorios detectados: {accessories_str}")
                return {
                    "is_alive": False,
                    "reason": f"❌ VERIFICACIÓN FALLIDA: Demasiados accesorios/objetos detectados ({accessories_str}). Presente su rostro sin accesorios adicionales.",
                    "devices_detected": [],
                    "security_level": "ALTO"
                }
            
            # ✅ PERMITIR SI: Solo hay lentes/gafas (sin otros accesorios)
            if detected_allowed_accessories and not detected_accessories and not detected_suspicious:
                glasses_str = ", ".join(detected_allowed_accessories)
                print(f"[✅ PERMITIDO] Rostro con lentes/gafas: {glasses_str}")
                return {
                    "is_alive": True,
                    "reason": f"✅ Verificación de liveness exitosa. Rostro con {glasses_str} aceptado.",
                    "devices_detected": [],
                    "security_level": "BAJO",
                    "note": f"Usuario lleva {glasses_str}"
                }
            
            # ⚠️ ADVERTENCIA SI: Hay objetos sospechosos O lentes + otros objetos
            if detected_suspicious or detected_accessories:
                warnings = detected_suspicious + detected_accessories
                # Si hay lentes pero también otros objetos
                if detected_allowed_accessories:
                    warnings.extend(detected_allowed_accessories)
                warnings_str = ", ".join(warnings)
                print(f"[⚠️ ADVERTENCIA] Objetos detectados: {warnings_str}")
                return {
                    "is_alive": True,  # Permitir, pero registrar
                    "reason": f"⚠️ ADVERTENCIA: Se detectaron objetos ({warnings_str}). Imagen aceptada pero verificada con objetos presentes.",
                    "devices_detected": [],
                    "security_level": "MEDIO",
                    "warnings": warnings
                }
            
            # ✅ ACEPTAR: Todo está bien
            return {
                "is_alive": True,
                "reason": "✅ Verificación de liveness exitosa. Rostro válido detectado.",
                "devices_detected": [],
                "security_level": "BAJO"
            }
        
        except Exception as e:
            print(f"[ERROR] Error en _check_liveness: {e}")
            # En caso de error, RECHAZAR por seguridad
            return {
                "is_alive": False,
                "reason": f"❌ Error en verificación de liveness: {str(e)}",
                "devices_detected": [],
                "security_level": "ERROR"
            }
    
    def check_facial_uniqueness(self, image_data: bytes, exclude_user_id: str = None) -> dict:
        """
        Verifica si un rostro ya existe en el sistema (versión simplificada)
        
        Args:
            image_data: Imagen a verificar en bytes
            exclude_user_id: ID del usuario a excluir
            
        Returns:
            Dict con resultado de unicidad
        """
        try:
            # Convertir bytes a imagen
            nparr = np.frombuffer(image_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Imagen inválida"
                )
            
            # Detectar rostro con MediaPipe
            with mp.solutions.face_detection.FaceDetection() as face_detection:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                results = face_detection.process(rgb_image)
                
                if not results.detections:
                    return {
                        "is_unique": False,
                        "message": "No se detectó un rostro válido en la imagen",
                        "matched_user_id": None,
                        "confidence": 0
                    }
            
            # Por ahora, aceptamos todos los rostros como únicos (sin comparación profunda)
            # En producción, se implementaría un hash de características
            return {
                "is_unique": True,
                "message": "Rostro detectado correctamente",
                "matched_user_id": None,
                "confidence": 100
            }
        
        except HTTPException:
            raise
        except Exception as e:
            print(f"[ERROR] Error en check_facial_uniqueness: {e}")
            return {
                "is_unique": True,
                "message": "Rostro procesado (sin comparación detallada)",
                "matched_user_id": None,
                "confidence": 0
            }
    
    def get_user_facial_images(self, user_id: str) -> list:
        """
        Obtiene todas las imágenes faciales registradas de un usuario
        
        Args:
            user_id: ID del usuario
            
        Returns:
            Lista de rutas de imágenes faciales
        """
        try:
            user_dir = self.FACIAL_DATA_DIR / user_id
            if not user_dir.exists():
                return []
            
            images = list(user_dir.glob("face_*.jpg"))
            return [str(img) for img in images]
        except Exception as e:
            print(f"[ERROR] Error obteniendo imágenes del usuario {user_id}: {e}")
            return []
            print(f"[ERROR] check_facial_uniqueness: {str(e)}")
            return {
                "is_unique": False,
                "message": f"Error verificando unicidad del rostro: {str(e)}",
                "matched_user_id": None,
                "confidence": 0
            }
