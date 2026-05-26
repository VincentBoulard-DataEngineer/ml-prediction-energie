"""
Script de test de l'API
"""

import os
import json
import requests
from dotenv import load_dotenv

load_dotenv()

url = os.getenv("API_URL", "http://localhost:3000/predict")

payload = {
  "data": {
    "PropertyGFATotal": 25000,
    "NumberofBuildings": 1,
    "NumberofFloors": 1,
    "nb_sources": 2,
    "building_age": 30,
    "Longitude": -122.33,
    "Latitude": 47.61,
    "TypeGroup": "Office"
  }
}

HEADERS = {
  "Accept": "application/json",
  "Content-Type": "application/json",
}

def main():
    """
    Envoi de requête et lecture de réponse
    """

    try:
        r = requests.post(url, json=payload, headers=HEADERS, timeout=30)
    except requests.RequestException as e:
        print(f"Erreur réseau: {e}")
        raise SystemExit(1) from e

    print(f"POST {url}")
    print(f"Statut réponse : {r.status_code}")

    try:
        print(f"Prédiction : {json.dumps(r.json(), ensure_ascii=False, indent=2)}")
    except ValueError:
        print(r.text)

    raise SystemExit(0 if 200 <= r.status_code < 300 else 1)

if __name__ == "__main__":
    main()
