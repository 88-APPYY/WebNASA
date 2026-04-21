import os
import math
import random
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from scipy.io import wavfile
from io import BytesIO
from datetime import datetime

# 初始化Flask应用
app = Flask(__name__)
CORS(app)  # 解决跨域问题

# 配置
DATA_DIR = "data"
AUDIO_DIR = "audio"
NASA_DATA_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+pl_name,pl_eqt,pl_orbper,st_dist,pl_radj,pl_bmasse,sy_snum,pl_disc+from+ps+where+pl_disc_facility='Kepler'&format=csv"

# 确保数据和音频目录存在
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(AUDIO_DIR, exist_ok=True)

# 数据文件路径
PLANETS_DATA_PATH = os.path.join(DATA_DIR, "exoplanets_data.csv")

# 大气成分数据（模拟，实际应用中可从更详细的NASA数据中获取）
ATMOSPHERE_DATA = {
    "Kepler-452 b": {
        "oxygen": 30,
        "methane": 20,
        "carbon_dioxide": 40,
        "other": 10
    },
    "WASP-39 b": {
        "oxygen": 5,
        "methane": 15,
        "carbon_dioxide": 20,
        "water_vapor": 60
    },
    "HD 209458 b": {
        "oxygen": 2,
        "methane": 8,
        "carbon_dioxide": 30,
        "hydrogen_helium": 60
    },
    "TRAPPIST-1 e": {
        "oxygen": 40,
        "methane": 10,
        "carbon_dioxide": 25,
        "nitrogen": 25
    }
}

# 光谱数据（模拟）
def generate_spectrum_data(planet_name):
    """为不同行星生成模拟光谱数据"""
    base_oxygen = [
        [400, 0.2 + random.uniform(-0.05, 0.05)],
        [450, 0.4 + random.uniform(-0.05, 0.05)],
        [500, 0.6 + random.uniform(-0.05, 0.05)],
        [550, 0.5 + random.uniform(-0.05, 0.05)],
        [600, 0.3 + random.uniform(-0.05, 0.05)],
        [650, 0.2 + random.uniform(-0.05, 0.05)],
        [700, 0.1 + random.uniform(-0.05, 0.05)]
    ]
    
    base_methane = [
        [400, 0.1 + random.uniform(-0.05, 0.05)],
        [450, 0.2 + random.uniform(-0.05, 0.05)],
        [500, 0.3 + random.uniform(-0.05, 0.05)],
        [550, 0.4 + random.uniform(-0.05, 0.05)],
        [600, 0.3 + random.uniform(-0.05, 0.05)],
        [650, 0.2 + random.uniform(-0.05, 0.05)],
        [700, 0.1 + random.uniform(-0.05, 0.05)]
    ]
    
    # 根据行星调整光谱数据
    if planet_name == "Kepler-452 b":
        return {
            "oxygen": [[x, y * 1.2] for x, y in base_oxygen],
            "methane": [[x, y * 1.1] for x, y in base_methane]
        }
    elif planet_name == "WASP-39 b":
        return {
            "oxygen": [[x, y * 0.3] for x, y in base_oxygen],
            "methane": [[x, y * 0.8] for x, y in base_methane]
        }
    elif planet_name == "HD 209458 b":
        return {
            "oxygen": [[x, y * 0.2] for x, y in base_oxygen],
            "methane": [[x, y * 0.5] for x, y in base_methane]
        }
    elif planet_name == "TRAPPIST-1 e":
        return {
            "oxygen": [[x, y * 1.5] for x, y in base_oxygen],
            "methane": [[x, y * 0.6] for x, y in base_methane]
        }
    else:
        return {
            "oxygen": base_oxygen,
            "methane": base_methane
        }

# 行星描述数据
PLANET_DESCRIPTIONS = {
    "Kepler-452 b": "Kepler-452 b 被称为'地球的大表哥'，是一颗位于天鹅座的系外行星，距离地球约1400光年。它围绕着一颗与太阳相似的G型主序星运行，位于其恒星的宜居带内，这意味着它可能拥有液态水存在的条件。<br><br>这颗行星的半径约为地球的1.6倍，质量估计是地球的5倍左右，可能是一颗岩石行星。它的公转周期约为385天，略长于地球的公转周期。<br><br>通过分析其大气光谱数据，科学家们正在寻找生命存在的迹象，如氧气、甲烷等气体的存在。这些气体的特定光谱特征可以通过精密的望远镜观测到。",
    "WASP-39 b": "WASP-39 b是一颗位于室女座的系外行星，距离地球约700光年。这是一颗热木星，其质量约为木星的0.28倍，半径约为木星的1.3倍。<br><br>WASP-39 b最引人注目的特征是其大气中富含水蒸气，这是詹姆斯·韦伯太空望远镜的重要发现之一。它的公转周期非常短，仅为4.1天，这意味着它非常接近其宿主恒星。<br><br>尽管WASP-39 b是一颗气态巨行星，不适合生命居住，但其详细的大气研究为我们理解系外行星的形成和演化提供了宝贵的数据。",
    "HD 209458 b": "HD 209458 b是第一颗被探测到大气的系外行星，也是第一颗被发现有蒸发物质从其大气层逃逸的行星。它位于飞马座，距离地球约150光年。<br><br>这颗行星是一颗热木星，其质量约为木星的0.69倍，半径约为木星的1.35倍。它的公转周期仅为3.5天，距离宿主恒星非常近，因此表面温度极高。<br><br>HD 209458 b的研究为我们提供了系外行星大气结构的重要见解，包括金属丰度、云层形成和大气逃逸过程。",
    "TRAPPIST-1 e": "TRAPPIST-1e是一颗位于水瓶座的系外行星，是TRAPPIST-1行星系统中最有希望存在生命的行星之一。它距离地球仅约40光年，是距离我们最近的潜在宜居行星之一。<br><br>这颗行星是一颗超级地球，质量约为地球的0.77倍，半径约为地球的0.92倍，很可能是一颗岩石行星。它位于宿主恒星的宜居带内，可能存在液态水。<br><br>TRAPPIST-1e的研究是当前系外行星研究的热点，科学家们正在努力确定其是否拥有大气层以及大气层的成分，这将为判断其宜居性提供关键线索。"
}

def fetch_nasa_data(force_refresh=False):
    """从NASA获取系外行星数据，如果本地已有数据且不强制刷新则使用本地数据"""
    if not force_refresh and os.path.exists(PLANETS_DATA_PATH):
        try:
            return pd.read_csv(PLANETS_DATA_PATH)
        except:
            pass  # 如果读取失败，将重新下载
    
    print("从NASA获取系外行星数据...")
    try:
        # 从NASA获取数据
        df = pd.read_csv(NASA_DATA_URL)
        
        # 数据清洗和处理
        df = df.rename(columns={
            "pl_name": "name",
            "pl_eqt": "temperature_kelvin",
            "pl_orbper": "orbital_period",
            "st_dist": "distance_light_years",
            "pl_radj": "radius_jupiter",
            "pl_bmasse": "mass_earth",
            "sy_snum": "star_count",
            "pl_disc": "discovery_year"
        })
        
        # 转换温度为摄氏度
        df["temperature_celsius"] = df["temperature_kelvin"] - 273.15
        
        # 保存到本地
        df.to_csv(PLANETS_DATA_PATH, index=False)
        print(f"数据已保存到 {PLANETS_DATA_PATH}")
        return df
    except Exception as e:
        print(f"获取NASA数据失败: {e}")
        # 如果获取失败，使用内置的示例数据
        if not os.path.exists(PLANETS_DATA_PATH):
            create_sample_data()
            return pd.read_csv(PLANETS_DATA_PATH)
        else:
            return pd.read_csv(PLANETS_DATA_PATH)

def create_sample_data():
    """创建示例数据，当无法从NASA获取数据时使用"""
    print("创建示例数据...")
    data = {
        "name": ["Kepler-452 b", "WASP-39 b", "HD 209458 b", "TRAPPIST-1 e"],
        "temperature_kelvin": [290, 1100, 1300, 230],
        "orbital_period": [385, 4.1, 3.5, 6.1],
        "distance_light_years": [1400, 700, 150, 40],
        "radius_jupiter": [0.15, 1.3, 1.35, 0.07],
        "mass_earth": [5, 280, 750, 0.77],
        "star_count": [1, 1, 1, 1],
        "discovery_year": [2015, 2011, 1999, 2016]
    }
    
    df = pd.DataFrame(data)
    df["temperature_celsius"] = df["temperature_kelvin"] - 273.15
    df.to_csv(PLANETS_DATA_PATH, index=False)

def generate_planet_audio(planet_name, planet_data):
    """根据行星数据生成音频文件"""
    audio_filename = f"{planet_name.replace(' ', '_')}.wav"
    audio_path = os.path.join(AUDIO_DIR, audio_filename)
    
    # 如果音频文件已存在，直接返回
    if os.path.exists(audio_path):
        return audio_filename
    
    # 音频参数
    sample_rate = 44100  # 采样率
    duration = 30  # 时长30秒
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    
    # 基于行星数据生成音频特征
    # 温度越高，基础频率越高
    base_freq = 100 + min(500, planet_data["temperature_celsius"] * 0.5)
    
    # 轨道周期越长，音调变化越慢
    周期_factor = max(0.1, 10 / planet_data["orbital_period"])
    
    # 大气成分影响不同频率的混合
    atmosphere = ATMOSPHERE_DATA.get(planet_name, ATMOSPHERE_DATA["Kepler-452 b"])
    
    # 生成不同频率的波形
    oxygen_wave = np.sin(2 * np.pi * (base_freq * 1.5) * t) * (atmosphere.get("oxygen", 0) / 100)
    methane_wave = np.sin(2 * np.pi * (base_freq * 0.8) * t) * (atmosphere.get("methane", 0) / 100)
    co2_wave = np.sin(2 * np.pi * (base_freq * 0.5) * t) * (atmosphere.get("carbon_dioxide", 0) / 100)
    
    # 添加一些变化，使声音更有趣
    modulation = 1 + 0.3 * np.sin(2 * np.pi *周期_factor * t)
    
    # 混合波形
    audio = (oxygen_wave + methane_wave + co2_wave) * modulation
    
    # 调整音量
    audio = audio * 0.3  # 降低音量，避免失真
    
    # 转换为16位整数格式
    audio = np.int16(audio * 32767)
    
    # 保存为WAV文件
    wavfile.write(audio_path, sample_rate, audio)
    print(f"生成音频文件: {audio_path}")
    
    return audio_filename

# 初始化数据
df = fetch_nasa_data()

# API接口
@app.route('/api/planets', methods=['GET'])
def get_planets_list():
    """获取行星列表"""
    planets = df["name"].unique().tolist()
    # 只保留我们有大气数据的行星
    valid_planets = [p for p in planets if p in ATMOSPHERE_DATA]
    return jsonify(valid_planets)

@app.route('/api/planet', methods=['GET'])
def get_planet_data():
    """获取特定行星的数据"""
    planet_name = request.args.get("name")
    
    if not planet_name:
        return jsonify({"error": "请提供行星名称"}), 400
    
    # 查找行星数据
    planet = df[df["name"] == planet_name].iloc[0].to_dict() if len(df[df["name"] == planet_name]) > 0 else None
    
    if not planet:
        return jsonify({"error": f"未找到行星 {planet_name} 的数据"}), 404
    
    # 生成音频
    audio_filename = generate_planet_audio(planet_name, planet)
    
    # 获取大气数据
    atmosphere = ATMOSPHERE_DATA.get(planet_name, ATMOSPHERE_DATA["Kepler-452 b"])
    
    # 生成光谱数据
    spectrum_data = generate_spectrum_data(planet_name)
    
    # 获取行星描述
    description = PLANET_DESCRIPTIONS.get(planet_name, f"{planet_name}是一颗系外行星，位于遥远的宇宙中。科学家们通过望远镜对其进行了观测和研究。")
    
    # 构建返回数据
    result = {
        "name": planet_name,
        "temperature": round(planet.get("temperature_celsius", 0), 1),
        "rotation_period": round(planet.get("orbital_period", 0), 1),
        "distance": round(planet.get("distance_light_years", 0), 1),
        "discovery_year": int(planet.get("discovery_year", 2000)),
        "mass_earth": round(planet.get("mass_earth", 0), 1),
        "atmosphere": atmosphere,
        "spectrum": spectrum_data,
        "description": description,
        "audio_url": f"/audio/{audio_filename}"
    }
    
    return jsonify(result)

@app.route('/audio/<filename>')
def get_audio(filename):
    """提供音频文件访问"""
    return send_from_directory(AUDIO_DIR, filename)

@app.route('/api/refresh-data', methods=['POST'])
def refresh_data():
    """刷新数据（从NASA重新获取）"""
    global df
    df = fetch_nasa_data(force_refresh=True)
    return jsonify({"message": "数据已刷新"})

@app.route('/')
def index():
    """提供前端页面"""
    return send_from_directory('.', 'frohand.html')

@app.route('/<path:filename>')
def static_files(filename):
    """提供静态文件（如图片）"""
    return send_from_directory('.', filename)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
    