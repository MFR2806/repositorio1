import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split


# 1. Leer datos
def read_data(file_route: str) -> pd.DataFrame:
    """Lee el archivo CSV y detecta automáticamente el separador."""
    try:
        # Intentar con ';' primero (más común en winequality)
        df = pd.read_csv(file_route, sep=';')
        print("File read successfully with separator ';'")
        return df
    except Exception:
        try:
            df = pd.read_csv(file_route, sep=',')
            print("File read successfully with separator ','")
            return df
        except Exception as e:
            print(f"Error reading the file: {e}")
            return pd.DataFrame()


# 2. Seleccionar columnas pH y quality
def select_col(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = df.columns.str.strip().str.lower()
    col_ph = [col for col in df.columns if "ph" in col]
    col_qual = [col for col in df.columns if "qual" in col]

    if not col_ph or not col_qual:
        print("Columns 'ph' or 'quality' not found.")
        return pd.DataFrame()

    df = df[[col_ph[0], col_qual[0]]]
    df.columns = ["ph", "quality"]
    return df


# 3. Convertir a numérico
def convert_to_num(df: pd.DataFrame) -> pd.DataFrame:
    df["ph"] = pd.to_numeric(df["ph"].astype(str).str.replace(",", "."), errors="coerce")
    df["quality"] = pd.to_numeric(df["quality"].astype(str).str.replace(",", "."), errors="coerce")
    df = df.dropna(subset=["ph", "quality"])

    print(f"Rows after numeric conversion: {len(df)}")
    return df


# 4. Normalizar relación pH / quality
def norm_rel(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        print("No data available to normalize.")
        return df

    df["ph_quality_ratio"] = df["ph"] / df["quality"]

    if df["ph_quality_ratio"].isna().all() or len(df) == 0:
        print("No valid rows for normalization.")
        return df

    scaler = MinMaxScaler()
    df["ph_quality_ratio_norm"] = scaler.fit_transform(df[["ph_quality_ratio"]])
    return df


# 5. Flujo principal
def main():
    df = read_data("winequality-red.csv")
    df = select_col(df)
    df = convert_to_num(df)

    if df.empty:
        print("No valid data to process. Exiting.")
        return

    df = norm_rel(df)

    if df.empty:
        print("Normalization failed: no valid data.")
        return

    df_final = df[["ph", "quality", "ph_quality_ratio", "ph_quality_ratio_norm"]]

    # División de datos
    train, temp = train_test_split(df_final, test_size=0.3, random_state=42)
    valid, test = train_test_split(temp, test_size=0.5, random_state=42)

    print("\nDivision of data completed")
    print(f"Train: {len(train)} | Validation: {len(valid)} | Test: {len(test)}")

    # Guardar archivo
    train.to_csv("results_winequality_ph_quality.csv", index=False)
    print("File 'results_winequality_ph_quality.csv' saved correctly")

    # Mostrar resumen
    print("\nDataset info:")
    print(df_final.info())
    print(df_final.head(10))
    print(df_final.describe())
    print(df_final.columns)
    print(df_final.shape)


# 6. Ejecutar script
if __name__ == "__main__":
    main()


