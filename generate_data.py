import random
import pandas as pd

random.seed(42)

# Har category ke andar (problem, priority) pairs
ISSUES = {
    "Wi-Fi/Network": [
        ("Wi-Fi is completely down and nobody can connect", "High"),
        ("internet has been not working for several days", "High"),
        ("Wi-Fi speed is very slow during the day", "Medium"),
        ("Wi-Fi keeps disconnecting again and again", "Medium"),
        ("signal strength is weak in this area", "Low"),
        ("need a Wi-Fi router installed near the seating area", "Low"),
    ],
    "Infrastructure": [
        ("ceiling is cracked and pieces are falling, dangerous for students", "High"),
        ("wall has a big crack and it looks unsafe", "High"),
        ("benches and desks are broken", "Medium"),
        ("door lock is damaged and does not close properly", "Medium"),
        ("paint is peeling off from the walls", "Low"),
        ("notice board is old and needs replacement", "Low"),
    ],
    "Lab Equipment": [
        ("computer is giving electric shocks and sparks", "High"),
        ("most computers are not working, practicals are getting missed", "High"),
        ("projector is not working during lab sessions", "Medium"),
        ("keyboards and mouse are faulty", "Medium"),
        ("need more chairs near lab systems", "Low"),
        ("lab software needs an update", "Low"),
    ],
    "Cleanliness": [
        ("washroom is extremely dirty and smells terrible, health risk", "High"),
        ("garbage is overflowing and not collected for days", "High"),
        ("dustbins are not cleaned regularly", "Medium"),
        ("floor is dirty and not mopped", "Medium"),
        ("need more dustbins around the area", "Low"),
        ("dust on the windows needs cleaning", "Low"),
    ],
    "Facilities": [
        ("no drinking water available since morning", "High"),
        ("water cooler is leaking and floor is slippery, risk of accidents", "High"),
        ("fans and lights are not working in the room", "Medium"),
        ("canteen food quality has gone down", "Medium"),
        ("parking area needs better marking", "Low"),
        ("need more charging points in the library", "Low"),
    ],
}

LOCATIONS = [
    "in the library", "in Block A", "in Block B", "in the computer lab",
    "in the canteen", "near the main gate", "in the hostel", "in classroom 204",
    "in the physics lab", "on the second floor", "in the seminar hall",
]

PREFIXES = ["", "Please look into this: ", "Urgent: ", "Complaint: ", "Sir/Madam, ", "Kindly note, "]
SUFFIXES = ["", " Please fix it soon.", " Kindly take action.", " This has been a problem for a while.", " Students are facing difficulty."]


def make_complaint(issue):
    prefix = random.choice(PREFIXES)
    loc = random.choice(LOCATIONS)
    suffix = random.choice(SUFFIXES)
    return f"{prefix}The {issue} {loc}.{suffix}".strip()


rows = []
for category, items in ISSUES.items():
    for issue, priority in items:
        for _ in range(20):  # har issue ke 20 variations
            rows.append({
                "complaint_text": make_complaint(issue),
                "category": category,
                "priority": priority,
            })

df = pd.DataFrame(rows)

# Thoda label noise (5%) taaki dataset real jaisa ho aur model 100% na ho
noise_idx = df.sample(frac=0.05, random_state=1).index
df.loc[noise_idx, "priority"] = [random.choice(["High", "Medium", "Low"]) for _ in noise_idx]

df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("data/complaints.csv", index=False)

print("Dataset ban gaya! Total rows:", len(df))
print(df["category"].value_counts())
print(df["priority"].value_counts())
print(df.head())