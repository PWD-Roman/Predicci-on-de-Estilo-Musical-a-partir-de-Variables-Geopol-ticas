import pyreadr
import pandas 
import os

def convert_rda_to_csv(rda_file_path):
    result = pyreadr.read_r(rda_file_path)

    for name, df in result.items():
        csv_filename = f"{name}.csv"
        df.to_csv(csv_filename, index=False)
        print(f"Objeto '{name}' guardado exitosamente como '{csv_filename}'")

archivo_entrada = "Data\songs.rda"

if os.path.exists(archivo_entrada):
    convert_rda_to_csv(archivo_entrada)
else:
    print(f"Error: El archivo '{archivo_entrada}' no existe.")