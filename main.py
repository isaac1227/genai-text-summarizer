from transformers import pipeline

# Cargamos un pipeline de resumen
resumidor = pipeline("summarization", model="facebook/bart-large-cnn")

def generar_resumen(texto):
    resumen = resumidor(texto, max_length=1000, min_length=25, do_sample=False)
    return resumen[0]['summary_text']

if __name__ == "__main__":
    texto = input("Introduce un texto a resumir: ")
    resumen = generar_resumen(texto)
    print("\nResumen:\n", resumen)
