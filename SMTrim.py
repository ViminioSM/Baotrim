import os
import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
import sys
import glob
import time
from typing import List, Tuple, Optional

NUMEROS_PARA_DELETAR = [
    '51', '52', '53', '54', '051', '052', '053', '054',
    '105', '106', '107', '108', '159', '160', '161', '162',
    '213', '214', '215', '216', '267', '268', '269', '270',
    '321', '322', '323', '324'
]

EXTENSOES_PARA_DELETAR = ['.jpg', '.png', '.jpeg', '.webp']
EXTENSOES_PARA_PROCESSAR_MARCA_DAGUA = ('.jpg', '.jpeg', '.png')
THRESHOLD_MATCH_TEMPLATE = 0.75
MAX_WORKERS_PROCESSAMENTO = os.cpu_count() or 4
MARGEM_BUSCA_VERTICAL = 20

def _extensao_para_imencode(extensao: str) -> str:
    ext = extensao.lower()
    if ext == '.jpeg':
        return '.jpg'
    return ext

def _print(silencioso: bool, msg: str) -> None:
    if not silencioso:
        print(msg)

def resource_path(relative_path: str) -> str:
    """Obtém o caminho absoluto para o recurso, funciona para dev e para PyInstaller"""
    try:
        # PyInstaller cria uma pasta temporária e armazena o caminho em _MEIPASS
        base_path = sys._MEIPASS
    except AttributeError:
        base_path = os.path.abspath(os.path.dirname(__file__))
    return os.path.join(base_path, relative_path)

def get_application_path() -> str:
    """Retorna o caminho do diretório da aplicação"""
    if getattr(sys, 'frozen', False):
        # Executável compilado
        return os.path.dirname(sys.executable)
    else:
        # Script Python normal
        return os.path.dirname(os.path.abspath(__file__))

def get_working_directory() -> str:
    """Retorna o diretório de trabalho atual para operações"""
    # Sempre usar o diretório onde o exe está localizado
    app_path = get_application_path()
    # Verificar se existe um diretório de trabalho específico
    work_dir = os.path.join(app_path, "trabalho")
    if os.path.exists(work_dir):
        return work_dir
    return app_path

# Configurações de diretórios
PASTA_RAIZ_OPERACOES = get_working_directory()
APP_DIR = get_application_path()

def encontrar_templates_disponiveis() -> List[str]:
    """Encontra todos os templates de marca d'água disponíveis"""
    templates_encontrados: List[str] = []
    templates_encontrados_norm: set[str] = set()
    locais_busca = [
        resource_path(""),  # Recursos internos (PyInstaller)
        APP_DIR,  # Diretório do executável
        PASTA_RAIZ_OPERACOES,  # Diretório de trabalho
        os.getcwd(),  # Fallback (não depende do modo EXE/script)
    ]
    locais_busca = [
        os.path.abspath(p)
        for p in locais_busca
        if p and os.path.exists(p)
    ]

    print("Procurando templates de marca d'água...")

    # Busca templates adicionais com padrões específicos
    padroes_busca = [
        "template_*.jpg", "template_*.jpeg", "template_*.png",
        "wm*.jpg", "wm*.jpeg", "wm*.png",
        "wm_*.jpg", "wm_*.jpeg", "wm_*.png",
        "marca_*.jpg", "marca_*.jpeg", "marca_*.png"
    ]

    for local in locais_busca:
        for padrao in padroes_busca:
            try:
                for arquivo in glob.glob(os.path.join(local, padrao)):
                    arquivo_norm = os.path.normcase(os.path.abspath(arquivo))
                    if arquivo_norm not in templates_encontrados_norm:
                        templates_encontrados.append(arquivo)
                        templates_encontrados_norm.add(arquivo_norm)
                        print(f"[+] Template adicional: {os.path.basename(arquivo)}")
            except Exception as e:
                print(f"Erro ao buscar em {local}: {e}")

    return templates_encontrados

def carregar_template(caminho_template: str) -> Optional[Tuple[np.ndarray, int, int]]:
    """Carrega um template de marca d'água e retorna a imagem (em escala de cinza) e suas dimensões"""
    try:
        if not os.path.exists(caminho_template):
            return None

        with open(caminho_template, 'rb') as f:
            img_bytes = f.read()
            nparr = np.frombuffer(img_bytes, np.uint8)
            template_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if template_img is None:
                print(f"Erro: Não foi possível decodificar o template {caminho_template}")
                return None

            template_gray = cv2.cvtColor(template_img, cv2.COLOR_BGR2GRAY)
            template_h, template_w = template_gray.shape[:2]
            return template_gray, template_h, template_w

    except Exception as e:
        print(f"Erro ao carregar template {caminho_template}: {e}")
        return None

def encontrar_marca_dagua_na_imagem(image_gray: np.ndarray, template_gray: np.ndarray, threshold: float) -> Optional[Tuple[int, int, int, int]]:
    """Encontra a posição da marca d'água na imagem usando template matching"""
    try:
        result = cv2.matchTemplate(image_gray, template_gray, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)

        if max_val >= threshold:
            template_h, template_w = template_gray.shape[:2]
            top_left = max_loc
            bottom_right = (top_left[0] + template_w, top_left[1] + template_h)
            return top_left[0], top_left[1], bottom_right[0], bottom_right[1]
    except Exception as e:
        print(f"Erro ao buscar marca d'água: {e}")

    return None

def encontrar_marca_dagua_topo_rodape(image_gray: np.ndarray, template_gray: np.ndarray, threshold: float, margem_vertical: int) -> Optional[Tuple[int, int, int, int]]:
    h, w = image_gray.shape[:2]
    th, tw = template_gray.shape[:2]
    if h < th or w < tw:
        return None

    roi_h = min(h, th + max(0, margem_vertical))
    if roi_h <= 0:
        return None

    topo = image_gray[:roi_h, :]
    coords = encontrar_marca_dagua_na_imagem(topo, template_gray, threshold)
    if coords:
        x1, y1, x2, y2 = coords
        return x1, y1, x2, y2

    if roi_h < h:
        y0 = max(0, h - roi_h)
        rodape = image_gray[y0:, :]
        coords = encontrar_marca_dagua_na_imagem(rodape, template_gray, threshold)
        if coords:
            x1, y1, x2, y2 = coords
            return x1, y1 + y0, x2, y2 + y0

    return None

def remover_marca_dagua_da_imagem(image: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    """Remove a marca d'água cortando a área especificada da imagem"""
    height, width = image.shape[:2]

    # Verifica se as coordenadas estão dentro dos limites da imagem
    if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
        print("Aviso: Coordenadas da marca d'água fora dos limites da imagem")
        return image

    # Cria uma nova imagem removendo a área da marca d'água
    if y1 == 0:  # Marca d'água no topo
        return image[y2:, :]
    elif y2 == height:  # Marca d'água na parte inferior
        return image[:y1, :]
    else:
        return image

def processar_imagem_com_multiplas_marcas(image_path: str, templates_info: List[Tuple[np.ndarray, int, int]], threshold: float, silencioso: bool) -> bool:
    """Processa uma imagem removendo múltiplas marcas d'água"""
    try:
        # Carrega a imagem
        with open(image_path, 'rb') as f:
            img_bytes = f.read()
            nparr = np.frombuffer(img_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if image is None:
                print(f"Erro: Não foi possível carregar a imagem {image_path}")
                return False

        image_modificada = False
        imagem_atual = image
        imagem_atual_gray = cv2.cvtColor(imagem_atual, cv2.COLOR_BGR2GRAY)

        # Tenta encontrar e remover cada marca d'água
        for i, (template_gray, template_h, template_w) in enumerate(templates_info):
            # Verifica se a imagem é grande o suficiente para o template
            if imagem_atual.shape[0] < template_h or imagem_atual.shape[1] < template_w:
                continue

            # Procura pela marca d'água
            coordenadas = encontrar_marca_dagua_topo_rodape(imagem_atual_gray, template_gray, threshold, MARGEM_BUSCA_VERTICAL)

            if coordenadas:
                x1, y1, x2, y2 = coordenadas
                _print(silencioso, f"Marca d'água {i+1} encontrada em {image_path} nas coordenadas ({x1},{y1}) - ({x2},{y2})")

                # Remove a marca d'água
                imagem_processada = remover_marca_dagua_da_imagem(imagem_atual, x1, y1, x2, y2)

                if imagem_processada.size > 0:
                    imagem_atual = imagem_processada
                    imagem_atual_gray = cv2.cvtColor(imagem_atual, cv2.COLOR_BGR2GRAY)
                    image_modificada = True
                else:
                    print(f"Aviso: Remoção da marca d'água {i+1} resultou em imagem vazia")

        # Salva a imagem se foi modificada
        if image_modificada:
            extensao = _extensao_para_imencode(os.path.splitext(image_path)[1])
            sucesso, buffer = cv2.imencode(extensao, imagem_atual)

            if sucesso:
                with open(image_path, 'wb') as f:
                    f.write(buffer.tobytes())
                return True
            else:
                _print(silencioso, f"Erro ao codificar imagem processada: {image_path}")
                return False

        return False

    except FileNotFoundError:
        print(f"Erro: Arquivo não encontrado: {image_path}")
        return False
    except Exception as e:
        print(f"Erro inesperado ao processar {image_path}: {e}")
        return False

def processar_lote_remocao_marcas_dagua(diretorio_imagens: str, templates_caminhos: List[str], threshold: float, silencioso: bool) -> Tuple[int, List[str]]:
    """Processa todas as imagens no diretório para remover múltiplas marcas d'água"""

    if not templates_caminhos:
        _print(silencioso, "Erro: Nenhum template de marca d'água encontrado")
        return 0, []

    # Carrega todos os templates
    templates_info = []
    for caminho_template in templates_caminhos:
        resultado = carregar_template(caminho_template)
        if resultado:
            templates_info.append(resultado)
            _print(silencioso, f"Template carregado: {os.path.basename(caminho_template)}")
        else:
            _print(silencioso, f"Falha ao carregar template: {os.path.basename(caminho_template)}")

    if not templates_info:
        _print(silencioso, "Erro: Nenhum template válido foi carregado")
        return 0, []

    templates_caminhos_normalizados = {
        os.path.normcase(os.path.abspath(template_path))
        for template_path in templates_caminhos
    }

    # Encontra todas as imagens para processar
    arquivos_imagem = []
    _print(silencioso, f"Procurando imagens em '{diretorio_imagens}' e subpastas...")

    arquivos_verificados = 0
    for raiz, _, arquivos in os.walk(diretorio_imagens):
        for arquivo in arquivos:
            arquivos_verificados += 1
            if not silencioso and arquivos_verificados % 500 == 0:
                print(f"Verificados {arquivos_verificados} arquivos...")

            caminho_completo = os.path.join(raiz, arquivo)
            caminho_completo_norm = os.path.normcase(os.path.abspath(caminho_completo))

            # Pula os próprios templates
            if caminho_completo_norm in templates_caminhos_normalizados:
                continue

            if arquivo.lower().endswith(EXTENSOES_PARA_PROCESSAR_MARCA_DAGUA):
                arquivos_imagem.append(caminho_completo)

    if not arquivos_imagem:
        _print(silencioso, "Nenhuma imagem encontrada para processar")
        return 0, []

    _print(silencioso, f"Encontradas {len(arquivos_imagem)} imagens para processamento")
    _print(silencioso, f"Usando {len(templates_info)} templates de marca d'água")

    # Processa as imagens em paralelo
    processadas_com_sucesso = 0
    arquivos_afetados: List[str] = []
    contador_progresso = 0
    total = len(arquivos_imagem)

    max_em_voo = max(1, MAX_WORKERS_PROCESSAMENTO * 4)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS_PROCESSAMENTO) as executor:
        it = iter(arquivos_imagem)
        futuros: dict = {}

        for _ in range(min(max_em_voo, total)):
            try:
                img_path = next(it)
            except StopIteration:
                break
            futuros[executor.submit(processar_imagem_com_multiplas_marcas, img_path, templates_info, threshold, silencioso)] = img_path

        while futuros:
            done, _ = wait(futuros, return_when=FIRST_COMPLETED)
            for futuro in done:
                img_path = futuros.pop(futuro)
                try:
                    if futuro.result():
                        processadas_com_sucesso += 1
                        arquivos_afetados.append(img_path)
                except Exception as exc:
                    _print(silencioso, f"Exceção ao processar {img_path}: {exc}")

                contador_progresso += 1
                if silencioso:
                    if contador_progresso == total or contador_progresso % 100 == 0:
                        print(f"{contador_progresso}/{total}")
                else:
                    if contador_progresso % 100 == 0 or contador_progresso == total:
                        print(f"Processadas {contador_progresso}/{total} imagens...")

                try:
                    proximo = next(it)
                except StopIteration:
                    proximo = None

                if proximo is not None:
                    futuros[executor.submit(processar_imagem_com_multiplas_marcas, proximo, templates_info, threshold, silencioso)] = proximo

    _print(silencioso, f"Remoção de marcas d'água concluída. {processadas_com_sucesso} de {len(arquivos_imagem)} imagens foram processadas com sucesso.")
    return processadas_com_sucesso, arquivos_afetados

def deletar_arquivos_especificos(pasta_raiz: str, numeros: List[str], extensoes: List[str]) -> bool:
    """Deleta arquivos específicos baseado nos números e extensões fornecidos"""

    apagou_algo = False
    numeros_set = set(numeros)
    extensoes_set = {e.lower() for e in extensoes}
    print(f"Procurando arquivos para deletar em '{pasta_raiz}' e subpastas...")

    arquivos_verificados = 0
    for raiz, _, arquivos in os.walk(pasta_raiz):
        for arquivo in arquivos:
            arquivos_verificados += 1
            if arquivos_verificados % 1000 == 0:
                print(f"Verificados {arquivos_verificados} arquivos para deleção...")

            nome_sem_ext, extensao = os.path.splitext(arquivo)

            if extensao.lower() in extensoes_set and nome_sem_ext in numeros_set:
                caminho_arquivo = os.path.join(raiz, arquivo)
                try:
                    os.remove(caminho_arquivo)
                    print(f"Deletado: {caminho_arquivo}")
                    apagou_algo = True
                except Exception as e:
                    print(f"Erro ao deletar {caminho_arquivo}: {e}")

    if not apagou_algo:
        print("Nenhum arquivo específico encontrado para deletar")
    else:
        print("Deleção de arquivos específicos concluída")

    return apagou_algo

def aguardar_entrada():
    """Aguarda entrada do usuário de forma compatível com exe"""
    try:
        if sys.stdin.isatty():
            input("\nPressione Enter para sair...")
        else:
            print("\nScript executado. Fechando em 3 segundos...")
            time.sleep(3)
    except (EOFError, KeyboardInterrupt):
        pass

def configurar_encoding():
    """Configura encoding para Windows"""
    if sys.platform.startswith('win'):
        try:
            import codecs
            sys.stdout.reconfigure(encoding='utf-8')
            sys.stderr.reconfigure(encoding='utf-8')
        except:
            try:
                os.system('chcp 65001 > nul')  # UTF-8
            except:
                pass

def main():
    """Função principal do script"""
    configurar_encoding()

    try:
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass

    print("=" * 70)
    print("       BAOTRIM - LIMPEZA E REMOCAO DE MARCAS D'AGUA")
    print("=" * 70)
    print(f"[DIR] Diretorio do aplicativo: {APP_DIR}")
    print(f"[DIR] Diretorio de trabalho: {PASTA_RAIZ_OPERACOES}")
    print(f"[SYS] Modo de execucao: {'EXE Compilado' if getattr(sys, 'frozen', False) else 'Script Python'}")
    print(f"[CPU] Workers paralelos: {MAX_WORKERS_PROCESSAMENTO}")

    silencioso = True
    if any(arg.lower() == '--verbose' for arg in sys.argv[1:]):
        silencioso = False
    if any(arg.lower() == '--silent' for arg in sys.argv[1:]):
        silencioso = True

    deletar_habilitado = any(arg.lower() == '--delete' for arg in sys.argv[1:])

    inicio = time.time()

    try:
        # Fase 1: Deletar arquivos específicos
        print("\n" + "-" * 50)
        print("[FASE 1] DELETANDO ARQUIVOS ESPECIFICOS")
        print("-" * 50)
        if deletar_habilitado:
            deletados = deletar_arquivos_especificos(PASTA_RAIZ_OPERACOES, NUMEROS_PARA_DELETAR, EXTENSOES_PARA_DELETAR)
        else:
            print("[SKIP] Delecao desativada (use --delete para ativar)")
            deletados = False

        # Fase 2: Remover marcas d'água
        print("\n" + "-" * 50)
        print("[FASE 2] REMOVENDO MARCAS D'AGUA")
        print("-" * 50)
        templates_disponiveis = encontrar_templates_disponiveis()

        if not templates_disponiveis:
            print("[AVISO] Nenhum template de marca d'agua encontrado!")
            print("\n[INFO] Para usar a remocao de marcas d'agua:")
            print("   1. Coloque arquivos de template no mesmo diretorio do programa")
            print("   2. Nomes aceitos: wm.jpg, wm.png, watermark.jpg, marca.png, etc.")
            print("   3. Ou use prefixos: template_*, wm_*, marca_*")
            print("\n[SKIP] Pulando remocao de marcas d'agua...")
            processadas = 0
            arquivos_afetados = []
        else:
            print(f"[OK] Encontrados {len(templates_disponiveis)} templates:")
            for i, template in enumerate(templates_disponiveis, 1):
                print(f"   {i}. {os.path.basename(template)}")

            processadas, arquivos_afetados = processar_lote_remocao_marcas_dagua(
                PASTA_RAIZ_OPERACOES,
                templates_disponiveis,
                THRESHOLD_MATCH_TEMPLATE,
                silencioso
            )

    except Exception as e:
        print(f"\n[ERROR] Erro durante execucao: {e}")
        processadas = 0
        deletados = False
        arquivos_afetados = []

    # Resumo final
    tempo_total = time.time() - inicio
    print("\n" + "=" * 70)
    print("                    RELATORIO FINAL")
    print("=" * 70)
    print(f"[DEL] Arquivos deletados: {'Sim' if deletados else 'Nao'}")
    print(f"[IMG] Imagens processadas: {processadas}")
    print(f"[TIME] Tempo total: {tempo_total:.2f} segundos")
    print("=" * 70)

    if arquivos_afetados:
        print(f"[AFT] Arquivos afetados ({len(arquivos_afetados)}):")
        for p in sorted(arquivos_afetados):
            try:
                print(f"   - {os.path.relpath(p, PASTA_RAIZ_OPERACOES)}")
            except Exception:
                print(f"   - {p}")

    if processadas > 0:
        print("[SUCCESS] Processamento concluido com sucesso!")
    else:
        print("[INFO] Nenhuma operacao realizada")

    print("Desenvolvido para limpeza automatizada de imagens")

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n[STOP] Script interrompido pelo usuario")
    except Exception as e:
        print(f"\n[CRITICAL] Erro critico inesperado: {e}")
        import traceback
        traceback.print_exc()
    finally:
        aguardar_entrada()