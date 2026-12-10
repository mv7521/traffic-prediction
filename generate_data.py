"""UP ke cities ke andar ke AREAS ka historical traffic data banata hai (60 din x 24 ghante).
Coordinates approximate hain. Real data mil jaye to traffic_data.csv replace kar do (same columns)."""
import numpy as np
import pandas as pd

# (city, area, lat, lon, type, base vehicles/hour)
RAW = [
("Lucknow","Hazratganj",26.8500,80.9490,"market",5200),("Lucknow","Charbagh",26.8320,80.9230,"station",5000),
("Lucknow","Alambagh",26.8130,80.9030,"station",4200),("Lucknow","Gomti Nagar",26.8560,81.0010,"office",4600),
("Lucknow","Aminabad",26.8420,80.9250,"market",4800),("Lucknow","Chowk",26.8700,80.9140,"market",4500),
("Lucknow","Aliganj",26.8887,80.9440,"residential",3200),("Lucknow","Amausi Airport",26.7606,80.8893,"airport",3000),
("Lucknow","KGMU",26.8690,80.9170,"hospital",3500),
("Kanpur","Kanpur Central",26.4535,80.3498,"station",4600),("Kanpur","Parade",26.4636,80.3447,"market",4400),
("Kanpur","Swaroop Nagar",26.4780,80.3380,"residential",3300),("Kanpur","Kakadeo",26.4730,80.2990,"college",3000),
("Kanpur","Govind Nagar",26.4333,80.3158,"residential",3000),("Kanpur","IIT Kanpur",26.5123,80.2329,"college",2200),
("Varanasi","Varanasi Junction",25.3270,82.9870,"station",4000),("Varanasi","Godowlia",25.3090,83.0100,"market",4200),
("Varanasi","Lanka BHU",25.2677,82.9913,"college",3200),("Varanasi","Assi Ghat",25.2880,83.0060,"tourist",3000),
("Varanasi","Sigra",25.3050,82.9950,"residential",3000),("Varanasi","Sarnath",25.3814,83.0243,"tourist",2200),
("Varanasi","Babatpur Airport",25.4524,82.8593,"airport",1800),
("Prayagraj","Civil Lines",25.4540,81.8340,"market",3800),("Prayagraj","Prayagraj Junction",25.4430,81.8260,"station",3800),
("Prayagraj","Allahabad University",25.4610,81.8590,"college",3000),("Prayagraj","Sangam",25.4247,81.8870,"tourist",2800),
("Prayagraj","Naini",25.3938,81.8736,"highway",2800),("Prayagraj","Phaphamau",25.5090,81.8650,"highway",2400),
("Agra","Taj Mahal",27.1751,78.0421,"tourist",3800),("Agra","Agra Cantt",27.1580,77.9900,"station",3800),
("Agra","Sanjay Place",27.1960,78.0070,"market",3600),("Agra","Sadar Bazar",27.1600,78.0040,"market",3300),
("Agra","Sikandra",27.2205,77.9488,"tourist",2600),("Agra","Fatehabad Road",27.1650,78.0350,"highway",3200),
("Agra","Idgah Bus Stand",27.1620,78.0150,"station",3200),
("Meerut","Meerut City Station",28.9894,77.7007,"station",3500),("Meerut","Begum Bridge",28.9900,77.7090,"market",3400),
("Meerut","Shastri Nagar",28.9765,77.7200,"residential",2800),("Meerut","Meerut Cantt",29.0150,77.7050,"office",2600),
("Meerut","Modipuram",29.0610,77.7080,"highway",2600),
("Ghaziabad","Ghaziabad Junction",28.6679,77.4347,"station",4600),("Ghaziabad","Vaishali",28.6450,77.3390,"residential",4200),
("Ghaziabad","Indirapuram",28.6400,77.3700,"residential",4500),("Ghaziabad","Vasundhara",28.6600,77.3600,"residential",4000),
("Ghaziabad","Sahibabad",28.6680,77.3560,"highway",4200),("Ghaziabad","Mohan Nagar",28.6680,77.4000,"highway",4400),
("Noida","Sector 18",28.5706,77.3218,"market",5200),("Noida","City Centre",28.5745,77.3560,"office",4800),
("Noida","Botanical Garden",28.5640,77.3340,"office",4600),("Noida","Sector 62",28.6280,77.3650,"office",5000),
("Noida","Pari Chowk",28.4650,77.5000,"highway",3200),
("Gorakhpur","Gorakhpur Junction",26.7510,83.3790,"station",3000),("Gorakhpur","Golghar",26.7580,83.3760,"market",3000),
("Gorakhpur","Gorakhnath Temple",26.7811,83.3687,"tourist",2400),("Gorakhpur","BRD Medical College",26.7340,83.4100,"hospital",2400),
("Bareilly","Bareilly Junction",28.3555,79.4150,"station",2800),("Bareilly","Civil Lines",28.3600,79.4300,"market",2700),
("Bareilly","Kutubkhana",28.3570,79.4270,"market",2600),("Bareilly","IVRI Izatnagar",28.3770,79.4120,"college",2000),
("Aligarh","Aligarh Junction",27.8830,78.0720,"station",2700),("Aligarh","AMU",27.9161,78.0791,"college",2900),
("Aligarh","Marris Road",27.8930,78.0760,"market",2600),("Aligarh","Center Point",27.9000,78.0820,"market",2400),
("Mathura","Mathura Junction",27.4790,77.6740,"station",2400),("Mathura","Krishna Janmabhoomi",27.5046,77.6700,"tourist",2600),
("Mathura","Holi Gate",27.4960,77.6730,"market",2400),("Mathura","Vrindavan Banke Bihari",27.5810,77.7000,"tourist",2600),
("Jhansi","Jhansi Junction",25.4440,78.5800,"station",2400),("Jhansi","Jhansi Fort",25.4590,78.5560,"tourist",1800),
("Jhansi","Elite Chauraha",25.4500,78.5760,"market",2200),("Jhansi","Bundelkhand University",25.4340,78.5840,"college",1800),
("Moradabad","Moradabad Junction",28.8420,78.7700,"station",2700),("Moradabad","Civil Lines",28.8350,78.7800,"market",2500),
("Moradabad","Peetal Nagri",28.8480,78.7760,"market",2600),("Moradabad","Ramganga Vihar",28.8630,78.7430,"residential",2200),
("Ayodhya","Ram Mandir",26.7957,82.1943,"tourist",3200),("Ayodhya","Hanuman Garhi",26.7978,82.1996,"tourist",2600),
("Ayodhya","Ayodhya Junction",26.7860,82.1990,"station",2200),("Ayodhya","Ram Ki Paidi",26.8040,82.2060,"tourist",2200),
("Ayodhya","Ayodhya Airport",26.7430,82.1470,"airport",1600),
("Saharanpur","Saharanpur Junction",29.9640,77.5460,"station",2300),("Saharanpur","Clock Tower",29.9690,77.5460,"market",2300),
("Saharanpur","Delhi Road",29.9450,77.5300,"highway",2200),("Saharanpur","Behat Road",29.9890,77.5400,"highway",1900),
]
AREA_DF = pd.DataFrame(RAW, columns=["city", "name", "lat", "lon", "type", "base"])
AREA_DF["area"] = AREA_DF["name"] + " (" + AREA_DF["city"] + ")"

PAT = {"market":[(11,6,.5),(18,5,1.0)], "station":[(8,5,.8),(18,5,.9)], "office":[(9,3,1.0),(18,3,1.0)],
       "residential":[(8,4,.7),(19,4,.8)], "college":[(8,3,.8),(14,4,.6),(17,3,.5)], "hospital":[(10,8,.8),(17,6,.6)],
       "tourist":[(11,6,.8),(17,6,.8)], "airport":[(6,4,.7),(14,6,.6),(21,4,.7)], "highway":[(9,4,.8),(18,4,.9)]}

def pattern(h, t):
    return 0.2 + sum(a * np.exp(-((h - p) ** 2) / w) for p, w, a in PAT[t])

def main():
    rng = np.random.default_rng(42)
    days = pd.date_range("2026-09-01", periods=60, freq="D")
    rows = []
    for r in AREA_DF.itertuples():
        for d in days:
            rainy = int(rng.random() < 0.2)
            wk = (1.15 if r.type in ("market", "tourist") else 0.8) if d.dayofweek >= 5 else 1.0
            for h in range(24):
                v = r.base * pattern(h, r.type) * wk * (1.15 if rainy else 1.0) * rng.normal(1, 0.07)
                rows.append((r.city, r.area, r.type, r.lat, r.lon, d.date(), h, d.dayofweek, rainy, int(v)))
    df = pd.DataFrame(rows, columns=["city","area","type","lat","lon","date","hour","dayofweek","rainy","vehicles"])
    df.to_csv("traffic_data.csv", index=False)
    print("traffic_data.csv ban gayi:", len(df), "rows,", len(AREA_DF), "areas")

if __name__ == "__main__":
    main()
