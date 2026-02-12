
import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from skimage import color
import requests
from io import BytesIO

# --- CONFIGURACIÓN DE PÁGINA ---
st.set_page_config(
    page_title="Piccolo - Comparador de Telas",
    page_icon="🧵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- ESTILOS CSS PERSONALIZADOS ---
# Usamos el verde extraído del logo
BRAND_GREEN = "#328859"  # Verde Piccolo Extraído
TEXT_COLOR = "#333333"

st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&display=swap');
    
    html, body, [class*="css"] {{
        font-family: 'Outfit', sans-serif;
        color: {TEXT_COLOR};
    }}
    
    .stApp {{
        background-color: #f9f9f9;
    }}
    
    /* Header estilizado */
    h1, h2, h3 {{
        color: {BRAND_GREEN};
        font-weight: 600;
    }}
    
    /* Botones */
    .stButton>button {{
        background-color: {BRAND_GREEN};
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
    }}
    .stButton>button:hover {{
        background-color: #004d35;
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
        color: white;
    }}
    
    /* Input de archivo */
    .stFileUploader section {{
        background-color: white;
        border: 2px dashed {BRAND_GREEN};
        border-radius: 10px;
        padding: 20px;
    }}
    
    /* Tarjetas de productos */
    .product-card {{
        background-color: white;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        text-align: center;
        transition: transform 0.2s;
        height: 100%;
    }}
    .product-card:hover {{
        transform: translateY(-5px);
        box-shadow: 0 8px 12px rgba(0,0,0,0.1);
    }}
    .product-img {{
        width: 100%;
        border-radius: 8px;
        max-height: 150px;
        object-fit: cover;
        margin-bottom: 10px;
    }}
    .color-swatch {{
        width: 100%;
        height: 60px;
        border-radius: 8px;
        margin-bottom: 10px;
        box-shadow: inset 0 0 4px rgba(0,0,0,0.1);
    }}
    
    /* Barra de Progreso */
    .stProgress > div > div > div > div {{
        background-color: {BRAND_GREEN};
    }}
    </style>
""", unsafe_allow_html=True)

# --- FUNCIONES DE CARGA Y PROCESAMIENTO ---

@st.cache_data
def load_data():
    """Carga y limpia el dataset de telas."""
    try:
        df = pd.read_csv("base_datos_telas.csv")
        
        # Parsear la columna Color_RGB que viene como string "(R, G, B)"
        def parse_rgb(rgb_str):
            try:
                if isinstance(rgb_str, str):
                    # Eliminar paréntesis y split
                    parts = rgb_str.replace("(", "").replace(")", "").split(",")
                    return tuple(map(int, parts))
                return None
            except:
                return None

        df['rgb_tuple'] = df['Color_RGB'].apply(parse_rgb)
        
        # Eliminar filas con RGB inválido
        df = df.dropna(subset=['rgb_tuple'])
        
        # Convertir a array numpy para cálculos rápidos
        # Normalizamos a 0-1 para skimage si es necesario, pero deltaE de skimage suele manejar Lab 
        # La conversión RGB a Lab requiere sRGB normalizado (0-1) o uint8 ???
        # skimage.color.rgb2lab espera floats [0,1] o uint8 [0,255]. Retorna Lab.
        
        return df
    except Exception as e:
        st.error(f"Error al cargar la base de datos: {e}")
        return pd.DataFrame()

def extract_colors(image, k=5):
    """Extrae los k colores dominantes de una imagen usando K-Means."""
    # Redimensionar para velocidad
    img = image.resize((150, 150))
    img_array = np.array(img)
    
    # Si tiene canal alpha, lo ignoramos para el color, o lo usamos para filtrar fondo
    if img_array.shape[2] == 4:
        img_array = img_array[:, :, :3]
        
    # Flattear la imagen
    pixels = img_array.reshape(-1, 3)
    
    # K-Means
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(pixels)
    
    colors = kmeans.cluster_centers_.astype(int)
    return colors

def get_closest_fabrics(target_rgb, fabric_df, n=2):
    """
    Encuentra las n telas más cercanas usando distancia CIELAB Delta E.
    target_rgb: Tupla (R, G, B) ints 0-255
    """
    # 1. Convertir Target RGB a Lab
    # skimage rgb2lab espera un array pixel (h, w, 3). Haremos un pixel simulado.
    target_pixel = np.array([[target_rgb]], dtype=np.uint8)
    target_lab = color.rgb2lab(target_pixel)[0][0] # Extraer el valor Lab
    
    candidates = []
    
    # Esto podría optimizarse vectorizando, pero iterar es seguro para comprensión
    # y el dataset no es masivo (miles de filas es ok).
    
    # Vectorización
    if fabric_df.empty:
        return pd.DataFrame()

    # Extraer todos los RGBs del dataframe a un array numpy (N, 3)
    rgb_values = np.array(fabric_df['rgb_tuple'].tolist(), dtype=np.uint8)
    
    # Convertir todos a Lab de una vez (N, 1, 3) -> (N, 3)
    # rgb2lab shape input: (M, N, 3) -> output (M, N, 3)
    # Hacemos reshape a (N, 1, 3) para simular una columna de pixeles
    lab_values = color.rgb2lab(rgb_values.reshape(-1, 1, 3)).reshape(-1, 3)
    
    # Calcular Delta E (CIE2000 es el mejor estándar perceptual)
    # deltaE_ciede2000 espera dos arrays Lab. Compararemos target_lab vs cada fila.
    
    # target_lab es (3,). lab_values es (N, 3).
    # deltaE funciones a veces no broadcastan bien dependiendo de la versión.
    # deltaE_ciede2000(lab1, lab2). 
    
    # Calculamos distancia para cada uno
    deltas = [color.deltaE_ciede2000(target_lab, lab_val) for lab_val in lab_values]
    
    # Añadir al DF temporal
    fabric_df_res = fabric_df.copy()
    fabric_df_res['delta_e'] = deltas
    
    # Ordenar y tomar top N
    top_matches = fabric_df_res.sort_values('delta_e').head(n)
    
    return top_matches

# --- INTERFAZ PRINCIPAL ---

# Sidebar
with st.sidebar:
    try:
        st.image("logo-piccolo.png", use_column_width=True)
    except:
        st.title("Piccolo")
        st.warning("Logo no encontrado (logo-piccolo.png)")
    
    st.markdown("### 🧵 Tu asistente de costura")
    st.info("""
    **¿Cómo funciona?**
    1. Sube una foto de tu proyecto.
    2. Detectamos los colores clave.
    3. Te sugerimos las mejores telas de nuestro inventario.
    """)
    st.markdown("---")
    st.markdown("Desarrollado para Piccolo Ind. SAS")

# Título Principal
st.title("Descubre tus Telas Ideales")
st.markdown("Sube la foto de tu proyecto y deja que nuestra IA encuentre la combinación perfecta de nuestra colección.")

# Carga de datos
df_telas = load_data()

# Widget de Entrada
uploaded_file = st.file_uploader("Sube la foto de tu proyecto (JPG, PNG)", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None and not df_telas.empty:
    
    # Contenedor para resultados
    main_container = st.container()
    
    # Barra de progreso
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        # PASO 1: Cargar y Mostrar Imagen (30%)
        status_text.text("Procesando imagen...")
        image = Image.open(uploaded_file)
        
        col_img, col_data = st.columns([1, 2])
        with col_img:
            st.image(image, caption="Tu Proyecto", use_column_width=True)
        
        progress_bar.progress(30)
        
        # PASO 2: Extracción de Colores (60%)
        status_text.text("Analizando paleta de colores (K-Means)...")
        dominant_colors = extract_colors(image, k=10)
        progress_bar.progress(60)
        
        # PASO 3: Recomendación (100%)
        status_text.text("Buscando las mejores coincidencias en el inventario...")
        
        st.subheader("🎨 Tu Paleta y Recomendaciones")
        
        # Iterar sobre los 5 colores detectados
        for i, color_rgb in enumerate(dominant_colors):
            matches = get_closest_fabrics(tuple(color_rgb), df_telas, n=2)
            
            # Crear un contenedor visual para cada "Fila" de resultados
            with st.container():
                st.markdown("---")
                cols = st.columns([1, 2, 2])
                
                # Columna 1: Color Detectado
                with cols[0]:
                    hex_color = '#%02x%02x%02x' % tuple(color_rgb)
                    st.markdown(f"**Color Detectado #{i+1}**")
                    st.markdown(f'<div class="color-swatch" style="background-color: {hex_color};"></div>', unsafe_allow_html=True)
                    st.caption(f"RGB: {tuple(color_rgb)}")

                # Columnas 2 y 3: Recomendaciones
                if not matches.empty:
                    for idx, (_, row) in enumerate(matches.iterrows()):
                        with cols[idx+1]:
                            st.markdown(f"**Sugerencia {idx+1}**")
                            
                            # Tarjeta HTML
                            card_html = f"""
                            <div class="product-card">
                                <img src="{row['URL_Imagen']}" class="product-img" onerror="this.src='https://via.placeholder.com/150?text=No+Image'">
                                <p style="font-weight:600; margin-bottom:5px;">{row['Nombre_Tela']}</p>
                                <p style="font-size:0.8em; color:gray;">Match: {100 - min(row['delta_e'], 100):.1f}%</p>
                                <a href="{row['URL_Imagen']}" target="_blank" style="text-decoration:none; color:{BRAND_GREEN}; font-size:0.9em;">Ver Imagen Grande</a>
                            </div>
                            """
                            st.markdown(card_html, unsafe_allow_html=True)

        progress_bar.progress(100)
        status_text.success("¡Análisis completado!")
        
    except Exception as e:
        st.error(f"Ocurrió un error al procesar la imagen: {e}")
        status_text.text("Error en el procesamiento.")

elif uploaded_file is None:
    st.info("👆 Sube una imagen para comenzar.")
elif df_telas.empty:
    st.warning("No se pudo cargar el inventario de telas. Verifica el archivo CSV.")


# --- FOOTER / EMBED CODE ---
st.markdown("---")
with st.expander("🛠 Ver código para insertar en WordPress"):
    st.code("""
    <iframe 
        src="URL_DE_TU_APP_STREAMLIT" 
        width="100%" 
        height="1200px" 
        frameborder="0" 
        scrolling="no">
    </iframe>
    """, language="html")
    st.caption("Copia y pega este código en un bloque HTML de tu página de WordPress.")
