# Dataset — AgroVision Altiplano

- **Fuente:** `Project-AgML/potato_leaf_disease_classification` (UC Davis AgML, Hugging Face Hub)
- **Total de imágenes reales de campo:** 3,076 fotografías RGB (estandarizadas a 256×256 JPEG)
- **Partición estratificada (semilla 42):** Entrenamiento 2,153 (70 %) · Validación 461 (15 %) · Prueba 462 (15 %)
- **Archivo índice:** `metadata.csv`

## Clases Fitopatológicas (7)
- **Bacteria** (Enfermedad Bacteriana): 569 imágenes — *Ralstonia solanacearum / Erwinia spp.*
- **Fungi** (Enfermedad Fúngica (Tizón Temprano)): 748 imágenes — *Alternaria solani y complejos fúngicos foliares*
- **Healthy** (Hoja Sana): 201 imágenes — *Sin patógenos detectados*
- **Nematode** (Daño por Nematodos): 68 imágenes — *Globodera pallida / Globodera rostochiensis (nematodo del quiste)*
- **Pest** (Daño por Plagas (Insectos)): 611 imágenes — *Epitrix spp. (pulguilla), Premnotrypes spp. (gorgojo) / minadores*
- **Phytopthora** (Tizón Tardío / Rancha): 347 imágenes — *Phytophthora infestans (oomiceto)*
- **Virus** (Virosis Foliar): 532 imágenes — *PVY, PVX, PLRV (virus de la papa)*