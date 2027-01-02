# IDEIAS — Janus

Registro de ideias, decisões (com os números que as motivaram) e avanços do
projeto. Atualizado a cada fase.

## Visão

Um visualizador **especializado e muito rápido** para séries temporais raster e
cubos de dados: abrir, navegar no tempo, inspecionar a série de qualquer pixel e
rodar análises de mudança/tendência — sem ser um SIG completo. Instalável no
Windows sem Python nem conda, e chamável pela linha de comando
(`jn serie.tif`).

## Decisões (e por quê)

### Dear ImGui + OpenGL, não uma GUI própria em Vulkan
- O trabalho de GPU é mínimo: estatísticas temporais de 5,5 Mpx × 41 datas em
  ~90 ms (uma vez); um quadro custa 0,2–0,4 ms de CPU.
- O gargalo é disco/descompressão, que Vulkan não resolve. Reescrever texto,
  widgets, docking e gráficos custaria meses sem ganho perceptível.
- O ImGui tem backends Vulkan e Metal, e o código de GPU está isolado atrás de
  `gpu.hpp` e `render_backend.hpp`: no macOS ele já roda em Metal (OpenGL é
  obsoleto lá); Windows e Linux continuam em OpenGL 3.3.

### Leitura em HD mecânico
- Medido a frio (GeoTIFF LZW em faixas de 1 linha, ~200 MB/data):
  - 1 thread: 1,2 s/data; **2 threads: 5,0 s/data** (a cabeça alterna entre arquivos).
  - Ler o arquivo inteiro: 1,46 s; leitor atual: 1,40 s; só os blocos necessários: 1,34 s.
- Conclusão: o leitor atual já está a ~5% do piso físico. As linhas usadas pelo
  overview ficam espalhadas pelo arquivo inteiro, então o disco varre tudo.
- Tentado e **revertido**: thread de pré-leitura separada da descompressão (sem
  ganho; juntar blocos próximos acabava lendo o arquivo inteiro).
- Mantido: HD detectado → 1 leitor sequencial; pinos, ROI e tiles esperam o
  overview terminar no HD.
- Ganho real no HD só mudando o layout dos dados (COG com overviews internos) ou SSD.
- Medido de novo em 2026-10-08 (série 215_066, 41 datas de 7441×7317, Float32
  LZW em faixas de 1 linha, HD Seagate ST4000DM004 de 5400 rpm): o Gerenciador
  de Tarefas mostra só ~61 MB/s e ~66% de uso, mas o leitor pede 1 de cada ~3
  faixas (overview 1:3,15) e o disco passa por cima das outras: 61 × 3 ≈ 180
  MB/s, o teto do disco. ~45 s a frio; ~28 s com os arquivos já na RAM (aí o
  limite é a CPU de 1 leitor).
- **COG medido** (mesma série convertida, DEFLATE + preditor, blocos 512,
  overviews NEAREST): pixels idênticos; 8,5 → 9,0 GB; 4,4 min para converter.
  O Janus pede 1,6 GB em vez de 2,6 GB e leva 11 s em vez de 28 s (arquivos na
  RAM). Ganho menor que o estimado porque o overview do Janus (1:3,15) cai
  entre os níveis do COG (1:2 e 1:4) e o GDAL lê o 1:2. Usar o nível 1:4 (≈400
  MB por série, poucos segundos) exigiria um overview de menos resolução.
  Decisão: os dados ficam como estão; nada de conversão por enquanto.
- **Cache do overview gravado data a data** (índice das datas prontas depois do
  cabeçalho): fechar o Janus no meio da leitura não perde nada; a próxima
  abertura lê o que já existe e só busca no HD as datas que faltam (testado:
  morto aos 15 s com 14/41 datas; reaberto, leu só as 27 restantes em ~28 s).
  Caches do formato anterior (completos, sem índice) continuam válidos.

### Abertura rápida
- Medição (`jn --measure-startup`): GDAL 7 ms; janela + OpenGL ~137 ms;
  primeiro quadro ~145 ms. Quase tudo é o driver criando a janela/contexto.
- A leitura dos metadados da série roda em segundo plano: abrir um cubo de 41
  arquivos no HD não atrasa a janela (primeiro quadro de 287 → ~150 ms).
- Regra: nada novo entra no caminho até o primeiro quadro. O Zeit sobe depois,
  em segundo plano.

### Linha de comando: só visualização rápida
- `jn arquivo/pasta` abre e mostra; opções só para isso (`--band`, memória,
  threads) e para desenvolvimento/testes. Bandas por data, índice (diferença
  normalizada), máscara de qualidade e ferramentas do Zeit ficam **na interface**,
  sem comandos na CLI (decisão de 2026-10-08).

### Integração com o Zeit
- **Processo separado** (servidor Python), não Python embutido nem ligação direta
  do C++ do Zeit:
  - usa o Zeit como ele é (C++ + Python), sem copiar lógica;
  - um erro no Zeit não derruba a interface;
  - dois GDAL (o do Janus e o do rasterio) convivem sem conflito de DLL;
  - (nota de 2026-11-06: este desenho foi trocado; o `zeit-core` é hoje uma crate ligada no executável (`janus-zeit`), e o Janus e o Zeit estão sob GPL-3.0-or-later.)
- **Runtime Python privado e invisível** dentro da instalação (`runtime\`), com
  o Zeit da wheel do PyPI e só as dependências necessárias (numpy, scipy,
  rasterio, dask, xarray). Sem PyTorch/Earth Engine (somariam GBs).
- **Ponte no repositório do Janus** (não no Zeit), usando só a API pública do Zeit.
  O Zeit continua uma biblioteca pura.
- **Menu gerado pelo servidor**: ele descreve as ferramentas (parâmetros, tipos,
  padrões, ajuda, dados exigidos, saídas) e o Janus monta os formulários. Novo
  algoritmo/parâmetro = editar Python, sem recompilar o Janus.
- Três níveis de execução:
  1. **pixel** (série já na memória → resultado em ~1 ms, modelo desenhado no gráfico);
  2. **ROI / área visível / cena**: o Zeit lê direto dos arquivos (via VRT gerado
     pelo Janus) com os batches C++/OpenMP dele; o Janus só acompanha progresso;
  3. **resultados** voltam como GeoTIFFs no mesmo grid e viram camadas no mapa.
- **Uma ferramenta = um módulo** `zeit_bridge/tool_*.py` (manifesto + `pixel()` +
  `chunk()`); a ponte cuida do protocolo, da leitura em faixas e da escrita dos
  GeoTIFFs. Um módulo com erro não derruba os outros (o erro vai no manifesto).
- Modo desenvolvedor: apontar para um Python próprio com o Zeit editável.
- Medido na 0.4.0: processo do Zeit pronto em ~1,2 s (em segundo plano, depois
  do primeiro quadro); LandTrendr por pixel com ida e volta de 8–16 ms; recorte
  de 512×512 px × 41 anos em ~5 s (incluindo ~1,5 s para o processo subir).
- Runtime: 437 MB (instalador de 122,6 MB). O primeiro carregamento depois de
  instalar levou 15 s (antivírus varrendo ~10 mil arquivos novos); por isso o
  instalador faz um "aquecimento" (`import zeit`) no fim.
- Limite de 260 caracteres de caminho do Windows: `site-packages` virou `sp`
  (caminho relativo mais fundo: 108 caracteres) e o instalador recusa pastas
  com mais de 140 caracteres, com mensagem, antes de copiar.
- Testes sem tocar na tela (`--selftest-zeit`, `--measure-startup`): a interface
  não é testada simulando mouse/teclado enquanto o usuário usa o computador.

### Embeddings de modelos de fundação (fase 17, pedida em 2026-10-10)
- **O que são**: um vetor por pixel e por ano (TESSERA: 128 dimensões, Sentinel-1
  e -2; AlphaEarth: 64, norma 1), sem unidade física nem sinal sazonal. No Janus
  cabem no modelo que já existe: **um arquivo por ano com D bandas**. As
  ferramentas temporais do Zeit (LandTrendr, BFAST...) não se aplicam (o Zeit as
  recusa), e o Janus as desabilita nessas camadas.
- **Baixar pelo Zeit** (`zeit.load_embeddings`), como o basemap: na seção
  Embeddings do painel Layers, "Add for the visible area" sobre qualquer série
  (ex.: uma série Landsat do LandTrendr); um job do Zeit grava um GeoTIFF por ano
  e a camada entra sozinha quando termina, reprojetada pela grade de warp se o
  CRS for outro. **Barra de progresso no mapa** (fase e estimativa), sem travar
  a interface; também em Tools → Tasks. Grade nativa de 10 m ou mais grossa
  (média, como recomenda o Zeit para escalas maiores), com o tamanho estimado
  antes de baixar e um limite.
  - Medido (2026-10-10, 1 km² na Serra da Tiririca, 2023): AlphaEarth 16 s na
    primeira vez (índice de 78 MB), TESSERA 8 s; ambos em UTM a 10 m.
  - Runtime: o `geotessera` puxa geopandas, matplotlib, scikit-learn,
    scikit-image, folium, icechunk... Instalado com `--no-deps` mais só o que
    `geotessera.registry`/`store` importam (geopandas e shapely sem pyogrio,
    zarr, obstore, numcodecs, pyarrow, requests): basta para os dois.
  - Arquivo: Int16 com escala/offset por banda (os metadados que qualquer SIG
    lê), nodata −32768, pixel-interleaved (o vetor de um pixel é contíguo),
    blocos de 256, DEFLATE com preditor; a etiqueta `ZEIT_EMBEDDING` do Zeit
    vai junto e identifica a camada.
- **PCA → RGB em C++**, não no Zeit: o PCA local da ROI tem de responder
  enquanto se arrasta o retângulo, sem ida e volta ao Python.
  - Os dados de todos os anos ficam num **store próprio em Int8** (escala por
    banda) na resolução do overview, [ano][pixel][dimensão]: o vetor de um pixel
    é contíguo para os produtos internos.
  - Covariância de uma amostra (≤ 65 536 vetores) num kernel SIMD (AVX2+FMA
    com escolha em tempo de execução, SSE2/NEON como base) em várias threads;
    os 3 primeiros autovetores por **iteração de subespaço** (potência em bloco
    com Rayleigh-Ritz) na matriz D × D. Formar a covariância custa N·D²/2 e
    iterar direto nos dados custaria N·D·2 por iteração e por vetor: com D ≤
    128, formar é mais barato.
  - **Um PCA para todos os anos** (amostra de todos): as cores querem dizer o
    mesmo em cada ano e a animação mostra mudança de verdade. Sinal de cada
    componente fixado (a maior carga positiva) para a cor não piscar; esticado
    entre os percentis 2 e 98 de cada componente.
  - **PCA local**: a mesma conta só com os pixels da ROI, aplicada ao mapa
    inteiro (o que está fora satura).
  - Projeção: escala e média dobradas nos pesos, então cada pixel é 3 produtos
    internos de Int8 com floats, direto numa imagem RGBA desenhada como o
    basemap (`drawImage`, sem shader novo, GL e Metal).
- **Similaridade de cosseno a um pino** (mapa) e **mudança entre anos**
  (distância de cosseno ao ano anterior, como o `zeit.embedding_change`), com
  colormap; no painel Embeddings, a similaridade ao longo dos anos para o
  cursor e os pinos ("esse pasto foi ficando parecido com a floresta?") e o
  perfil latente (as D dimensões) do cursor e dos pinos.

### Hiperespectral: EnMAP e outros (fase 19, pedida em 2026-10-10)
- **Hiperespectral em geral, com o EnMAP como primeiro caso**, não só EnMAP: o
  que é próprio do EnMAP é ler o `METADATA.XML` do L2A (comprimentos de onda,
  FWHM, bandas ruins); o resto vale para PRISMA, EMIT, DESIS, Tanager e qualquer
  ENVI com `wavelength` no cabeçalho, quase tudo lido pelo GDAL.
- **Não replicar a EnMAP-Box** (plugin do QGIS: bibliotecas espectrais,
  classificação e regressão, desmistura, correção atmosférica). O Janus fica na
  visualização rápida e em análises leves; o diferencial é **espectro e tempo**
  juntos, que a EnMAP-Box não tem como foco.
- **Cabe no modelo que já existe**: o cubo é pixel × eixo e o gráfico mostra a
  curva do pixel; com o eixo em comprimento de onda, o gráfico vira espectro.
  - Uma cena: o eixo é espectral (224 bandas de 400 a 2450 nm no EnMAP, 30 m).
  - Uma série de cenas: já abre como "várias bandas por data" (fase 4); falta
    escolher a banda e os índices **por nm** em vez de número de banda.
- **Fases**:
  1. Eixo espectral: ler comprimentos de onda e bandas ruins (ENVI, metadados
     do GDAL, `METADATA.XML` do EnMAP); gráfico em nm com espectros do cursor,
     dos pinos e da ROI (média e p10–p90); composições RGB por comprimento de
     onda (cor verdadeira, falsa-cor).
  2. Bandas e índices por nm em séries de cenas; índices de bandas estreitas.
  3. Similaridade espectral (ângulo espectral, como o SAM) e PCA, reaproveitando
     o código dos embeddings (fase 17): um vetor de 224 valores por pixel é o
     mesmo problema que os 64 do AlphaEarth.
- **Riscos**: tamanho (224 × ~1000 × 1000 em int16 ≈ 450 MB por cena: medir o
  overview e o cache em resolução total com uma cena real); as **bandas de
  absorção de água** (~1400 e ~1900 nm) fora do gráfico e das estatísticas,
  senão estragam a escala; a **sobreposição VNIR/SWIR** no gráfico.
- **Etapa 1 feita (2026-10-10)**:
  - A cena de exemplo de Groningen (L2A, 2022-08-10) vem em **ENVI** (BSQ +
    HDR, Int16, ganho 0,0001, nodata −32768), 1335 × 1288 × 224, UTM 32N.
    O GDAL 3.11 já dá o comprimento de onda de cada banda (`wavelength` +
    `wavelength_units` no domínio padrão; `CENTRAL_WAVELENGTH_UM` no IMAGERY,
    arredondado a 1 nm). O HDR não tem `bbl`: as 6 bandas de 1331 a 1391 nm
    vêm inteiras em nodata e não há bandas entre 1760 e 1939 nm.
  - Na entrega em GeoTIFF os comprimentos de onda só estão no
    `METADATA.XML` (`<bandCharacterisation>`); lido pelo `VSIIngestFile` do
    GDAL, porque os caminhos de um produto passam fácil dos 260 caracteres
    do Windows (o `std::ifstream` falhava).
  - Um arquivo só, com comprimento de onda em todas as bandas (≥ 3, todos
    diferentes) → `CubeInfo::spectral`: `Layer::time` em nm, em ordem; rótulos
    "650.2 nm". Abrir a pasta de um produto EnMAP abre só a imagem espectral.
  - Gráfico em nm, quebrado onde o passo passa de 3× a mediana (`plotRuns`);
    abre em cor verdadeira (modo RGB, 640/550/470 nm) na banda de 860 nm;
    composições por comprimento de onda no painel Display; camadas
    espectrais seguem a banda da ativa; ferramentas do Zeit desabilitadas;
    nunca categórico.
  - Medido na cena real (cache desligado): espectro exato de um pixel em
    1–5 ms, ROI de 256 × 256 × 224 em 186 ms; overview de 1095 × 1057.
  - Autoteste `--selftest-ui ... G` (estágios 90–93): um ENVI escrito do maior
    para o menor comprimento de onda e uma pasta de produto EnMAP em GeoTIFF
    com `METADATA.XML` (com um `bandID` fora de `<bandCharacterisation>` que
    deve ser ignorado) e uma camada de qualidade ao lado.
  - GeoTIFF **pixel-interleaved** (o padrão do `gdal_translate` com várias
    bandas) é ~70× mais lento: cada banda lida descomprime blocos com as 224.
    Medido (cena de Groningen, DEFLATE, blocos 256): overview 51,5 s e ROI de
    256² em 49,7 s; com `INTERLEAVE=BAND`, 0,7 s e 0,33 s. A descrição da
    série avisa (comprimido, pixel-interleaved, ≥ 16 bandas) e dá o comando.
- **Etapa 2 feita (2026-10-11)**:
  - Arquivos com comprimento de onda (`CubeInfo::bandNm`, na ordem do
    arquivo): numa série de cenas (um arquivo por data) as bandas levam o nm
    no nome e a série abre em NDVI (a banda 1 do EnMAP é 418 nm); lista
    "Index by wavelength" na seção Bands.
  - Índices (`spectralIndices`): NDVI, NDRE, NDWI, NDMI, NBR, NDSI, PRI, cada
    um com uma tolerância (50–60 nm nos largos, que aceitam uma banda de
    Landsat ou Sentinel-2; 15 no NDRE; 6 no PRI, de bandas estreitas).
  - Numa cena só: "Index map" no painel Display abre o mesmo arquivo como
    um mapa (uma data, a diferença normalizada de duas bandas, pelo mesmo
    caminho dos embeddings empacotados), datado pelo nome do produto,
    adicionado como camada ("NDVI - <camada>").
  - Uma pasta com vários produtos EnMAP em subpastas abre como série de
    cenas.
- **Etapa 3 feita (2026-10-11)**: o espectro de cada pixel como um vetor,
  pelo código dos embeddings (fase 17), sem duplicar nada.
  - A camada espectral ganha um `EmbeddingLayer` com `spectral` e um `info`
    próprio: um "ano" só, com todas as bandas do arquivo como dimensões. O
    armazenamento só é lido quando uma vista é escolhida (abrir uma cena não
    lê o arquivo duas vezes).
  - Dimensões sem nenhum dado na amostra (as bandas de absorção de água do
    EnMAP) são lidas como 0 (`EmbeddingStore::skip`, também na exportação):
    não contam no PCA nem no cosseno e não invalidam o pixel. Antes, um NaN
    numa dimensão invalidava o vetor: todos os pixels do EnMAP seriam
    inválidos.
  - Vistas: componentes principais (cena ou ROI) e similaridade (cosseno =
    SAM sem o arco-cosseno; o brilho não conta) ao cursor, a um pino ou à
    média da ROI; sem "mudança entre anos", "ano fixo" nem perfil latente (o
    espectro já está no gráfico). Botão "Principal components, similarity"
    no painel Display.
  - Autoteste G, estágios 94–100: NDVI de uma cena (uma data, valores),
    a série de três produtos (datas, nomes com nm, NDVI), o PCA do espectro
    (2 dimensões sem dados, todos os pixels válidos) e a similaridade contra
    o cosseno calculado do arquivo (erro ≤ 0,0012, da quantização Int8).
  - Falta: a sobreposição VNIR/SWIR (≈ 950–995 nm, os dois detectores
    alternados) faz um zigue-zague pequeno no gráfico; as máscaras de
    qualidade do EnMAP (`QL_QUALITY_CLOUD` etc., arquivos à parte) ainda não
    são usadas.
- **Dados para testar** (verificado em 2026-10-10):
  - Exemplos do enmap.org, sem cadastro, em L1B, L1C e L2A: Tirol (Áustria,
    2022-06-12, L2A 387 MB), Groningen (Países Baixos, 2022-08-10, 261 MB) e
    Nevada (EUA, 2023-07-07, 367 MB). Ex.:
    `https://www.enmap.org/data/example_data/Groningen_Netherlands_L2A.zip`.
  - A EnMAP-Box traz um recorte L2A de Potsdam (`enmap_potsdam.tif`, 2022-07-24)
    e a cena inteira.
  - Arquivo completo: gratuito (licença da DLR, uso comercial e não comercial,
    sem revenda), mas com **cadastro** (e-mail institucional ou exceção pedida à
    DLR); EOWEB GeoPortal ou o STAC do DLR Geoservice (coleção
    `ENMAP_HSI_L2A`, ARD), com autenticação.

### Vetores, ROI poligonal e animação (fases 20–22, pedidas em 2026-10-14)
- Pedidas juntas: dados de campo e de validação quase sempre chegam como
  vetores; talhões, clareiras e queimadas não são retângulos; e a animação
  para artigos e apresentações. Feitas em paralelo (a 22 num sub-agente, num
  worktree), com o merge e os testes no fim.
- **Vetores pelo OGR** do GDAL que já vem junto: nenhuma dependência nova.
  GeoJSON, Shapefile, GeoPackage (cada camada dele), KML, FlatGeobuf, GML, GPX
  e CSV de pontos (colunas `x`/`lon`/`longitude`..., sem CRS e dentro de
  ±180/±90 = lon/lat). As geometrias ficam nas coordenadas do arquivo e são
  postas na grade da camada ativa pelo PROJ (de novo só quando a grade muda:
  a chave é o CRS + o geotransform, não a camada), como o resto do mapa.
- **Desenho pelo ImGui** (linhas sobre cada painel de mapa), não na GPU do
  mapa: corte pelo que está na tela e ~1 vértice a cada 1,5 ponto de tela.
  Medido (`--measure-vectors`, série de 3000 × 3000 × 12, Release): 20 000
  pontos com discos antialiasados custavam 12,3 ms e 1,7 M vértices por
  quadro com a série inteira na tela; como quadrados quando há mais de 2000 na
  tela, 1,0 ms e 0,16 M. 5000 polígonos de 25 vértices (125 000): 9,7 ms com
  linhas de 1,5 e 3,5 pontos; com larguras inteiras (o ImGui as tira da
  textura da fonte) e o desbaste a 1,5 ponto, 2,0 ms e 0,25 M vértices;
  aproximado (8 pontos por pixel), 0,03–0,2 ms. Ler: ~115 ms cada arquivo;
  pôr na grade (lon/lat ou UTM 22S → UTM 23S): 10 ms (pontos) e 28 ms
  (polígonos); o elemento sob o cursor: 20–95 µs. Acima de 2 M vértices
  num quadro o resto espera um zoom maior (aviso no mapa).
- **ROI poligonal sem caminho novo de leitura**: a ROI continua sendo a
  caixa (lida como antes, cache em resolução total incluído) mais uma máscara
  dos centros de pixel dentro do polígono, a mesma que já servia à ROI de uma
  camada reprojetada (`Session::startRoi`); os anéis são par-ímpar, então
  buracos e multipolígonos não pedem nada à parte (`src/geom.*`). O PCA local
  dos embeddings, a similaridade à ROI e a dispersão usam a máscara; uma
  rodada do Zeit na ROI cobre a caixa (dito na janela da ferramenta).
- **Extrair séries**: o valor do pixel de cada ponto (data a data, os pontos
  em ordem de linha: os blocos ficam no cache do GDAL) e a média dos pixels
  dentro de cada polígono (lida na caixa, subamostrada acima de 1 Mpx), do
  cache em resolução total quando há. Medido: 20 000 pontos × 12 datas em
  1,5 s; 5000 polígonos × 12 datas em 2,1 s (arquivos LZW em faixas de 1
  linha, já na RAM). CSV largo (uma coluna por data) ou longo (uma linha por
  data), o longo para R/pandas e para camadas de datas diferentes.
- **Interpretação** como o TimeSync: o mapa vai a cada elemento, um pino
  (ponto) ou a ROI (polígono) põe a série no gráfico. `N` / `Shift+N`:
  pedidos `N`/`P`, mas `P` já toca a série (0.31.1), então anterior é
  `Shift+N` (e Page Up/Down). Rótulos `1`–`9` de um conjunto editável, `D` a
  data da mudança (a data no mapa), notas. Salvo um segundo depois de cada
  mudança em JSON na pasta de dados (por arquivo + camada, chave pelo `fid`):
  abrir o mesmo arquivo retoma o trabalho. Exportado com os campos do arquivo
  + `label`, `change_date`, `notes` (GeoPackage, GeoJSON, Shapefile pelo OGR,
  lendo as geometrias de novo; ou CSV com lon/lat).
- **Animação**: GIF com codificador próprio (sem biblioteca) e MP4/WebM pelo
  ffmpeg **externo**, alimentado por stdin: linkar o libav seria a maior
  dependência do projeto por um formato que muitos já têm instalado. Detalhes
  e medidas no histórico da 0.33.0.

### Nuvem, clima, estação e transectos (fases 25–28, pedidas em 2026-10-14)
- **COGs remotos pelo GDAL**, sem código de rede próprio: uma URL (`https://`,
  `s3://`, `gs://`, `az://`) vira o caminho do sistema de arquivos virtual
  (`/vsicurl/`, `/vsis3/`...) logo na entrada (`gdalPath`), e todo o resto do
  Janus (overview, série do cursor, tiles, cache do overview) lê como se fosse
  um arquivo. O overview pede ao GDAL a imagem inteira reduzida: num COG ele
  baixa só o nível de overview que basta; o cursor e os tiles baixam só os
  blocos que tocam.
  - Remoto não é HDD: leitores em paralelo (requisições HTTP se sobrepõem) e o
    cache em resolução total não é feito sozinho (seria baixar tudo).
  - Abrir sem listar a "pasta" (`GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR`) só
    para caminhos remotos, por thread: no global, arquivos locais perderiam os
    vizinhos (`.ovr`, `.aux.xml`, o `.hdr` do ENVI).
  - Opções globais só quando o usuário não as definiu: 3 tentativas, faixas
    consecutivas fundidas, 256 MB de blocos baixados em memória, S3/GCS sem
    assinatura quando não há credenciais (buckets públicos: Landsat,
    Sentinel-2), os certificados do basemap.
  - Uma série de URLs abre os arquivos 16 por vez (cada abertura são 1–2 idas
    e voltas): 6 COGs do Sentinel-2 em 2,7 s (4 em 5,0 s, um a um). A data vem
    do nome do arquivo ou, com cada arquivo numa pasta, da pasta
    (`.../S2B_23KPQ_20230811_0_L2A/B04.tif`).
- **NetCDF / Zarr / HDF pelo GDAL**: uma variável é um subdataset
  (`NETCDF:"f.nc":t2m`, `ZARR:"f.zarr":/t2m`) cujas bandas são as combinações
  das outras dimensões, e cada banda traz as suas coordenadas
  (`NETCDF_DIM_time`, `DIM_time_VALUE`): o cubo usa essas coordenadas, não a
  ordem das bandas. Tempo pelas convenções CF ("<unidade> since <data>") com os
  calendários de modelos (`noleap`, `360_day`, `all_leap`; a data vira a real
  mais próxima: 30 de fevereiro -> 28/29); "months/years since" inteiros contam
  meses e anos do calendário. Outras dimensões (nível, profundidade, membro):
  um nível de cada vez, trocado no painel Display como a banda.
  - O driver netCDF do conda-forge é um plugin (`libgdal-netcdf`, mais
    `libgdal-hdf5`): copiado para `gdalplugins/` no build e nos pacotes, e o
    Janus aponta `GDAL_DRIVER_PATH` só para ele. O Zarr já vem no núcleo.
  - Grade lon/lat sem grid mapping (quase todo arquivo de clima): WGS 84
    assumido, para basemap, vetores e outras camadas alinharem.
  - Conferido: valores idênticos aos do xarray (inclusive latitude crescente e
    "hours since 1900"); datas iguais às do cftime em noleap, 360_day, horário
    e "months since".
- **Estação e composição na GPU**: a estação é uma máscara de datas (o tempo
  da data vira NaN no vetor de datas do cubo), então as estatísticas temporais
  (o passe que já existia) só a ignoram; a composição (mediana, média, máximo,
  mínimo, contagem) é calculada no shader do mapa sobre as datas do overview a
  cada quadro, sem textura nova: mudar a data, a janela ou a estação custa um
  quadro. Mediana de até 64 valores (ordenação por inserção; acima disso, um a
  cada k) — o mesmo cálculo na CPU (faixa, histograma, barra de status) e no
  autoteste, que confere a cor do mapa contra uma referência independente.
- **Transecto em polilinha**: amostras espaçadas igualmente em distância ao
  longo da linha (distância geodésica por segmento em lon/lat), a distância
  acumulada no eixo X e os vértices como verticais tracejadas. Uma linha reta
  continua recortada na camada; a polilinha mantém a forma (e as distâncias a
  partir de A) e fica sem dado onde sai da camada. Uma linha de camada vetorial
  (Alt + clique) vira a polilinha (a parte mais longa de uma multilinha).

### Validação: amostra estratificada e acurácia (fases 29–32, pedidas em 2026-10-14)
- **Objetivo**: o Janus como a ferramenta desktop mais completa para validar
  mapas de mudança e de cobertura (LandTrendr, CCDC, BFAST, CODED, MapBiomas,
  TWDTW...) com as boas práticas de Olofsson et al. (2014): amostra
  estratificada, interpretação visual e acurácia com as áreas ajustadas e os
  seus intervalos de confiança. Substitui o vaivém QGIS + R + Excel; o rival
  desktop direto (AcATaMa, no QGIS) não tem séries temporais, o Collect Earth
  Online e o AREA2 são web.
- **Organizado pelas três partes do protocolo, não por algoritmo**
  (desenho amostral, desenho de resposta, análise). Um algoritmo só precisa
  produzir um raster: entra de graça.
  - **Estratos de qualquer raster por uma regra**: *classes* (camada
    categórica, mapa de classes do Zeit), *intervalos* de um mapa contínuo
    (magnitude, Δ), *eventos* (mudança × sem mudança, ou um estrato por
    período do ano de detecção) e a *combinação* de vários mapas (quantos
    deles chamam o pixel de mudança: "k de M"), com um **estrato de borda**
    (pixels sem mudança a até N pixels de uma mudança, onde se escondem os
    erros de omissão) e um limite opcional (a ROI ou os polígonos de uma
    camada vetorial).
  - **O rótulo descreve o terreno, não o mapa**: o intérprete dá a classe, a
    data, a confiança e outros eventos do ponto; a tradução rótulo → classe de
    cada mapa avaliado fica na análise ("Degradação" pode ser mudança para o
    CODED e não para o LandTrendr). Assim uma amostra rotulada avalia vários
    mapas: os estimadores de **Stehman (2014)** aceitam estratos diferentes
    das classes do mapa (com estratos = classes, são os de Olofsson et al.
    2014, eqs. 4–11).
  - **Unidade de avaliação: o pixel** (o padrão de Olofsson), desenhado como o
    seu quadrado no mapa.
- **Projeto num GeoPackage escolhido pelo usuário** (não na pasta de dados,
  como os rótulos da fase 21): camada `samples` (pontos no CRS do mapa, com
  estrato, linha, coluna e o rótulo final), tabelas `labels` (uma linha por
  ponto e intérprete), `strata` (área, peso, n, acurácia esperada) e
  `project` (a regra dos estratos, a semente, os mapas avaliados e as
  traduções), e o raster dos estratos ao lado (`<nome>_strata.tif`). Abre no
  QGIS, vai junto com o artigo e se divide entre intérpretes (os rótulos de
  outra cópia são juntados pelo id do ponto).
- **Sorteio em C++, não pelo Zeit** (mudança em relação à proposta): o Zeit
  0.52.1 tem `sampling_design`, `stratified_sample` e `accuracy`, mas não a
  borda nem a combinação de mapas, e o C++ dispensa o runtime Python. O mesmo
  método do Zeit: uma passada pelo mapa em resolução total, em faixas de
  linhas (contagens por estrato e linha, área de cada linha — esférica num CRS
  geográfico, raio autálico —, o raster dos estratos escrito na mesma
  passada), as posições sorteadas sem reposição em cada estrato e só as
  linhas sorteadas lidas de novo. O Zeit fica como a conferência: o autoteste
  roda o *Copy Python* (`zeit.accuracy(..., strata=<raster dos estratos>)`) e
  compara com os números do Janus.
- **Acurácia ao vivo em C++**: depois do sorteio, o estrato e a classe do mapa
  em cada ponto ficam fixos e o estimador é aritmética sobre alguns milhares de
  pontos (microssegundos), refeita a cada rótulo sem chamar a ponte. Conferida
  no autoteste contra o exemplo do artigo (Olofsson et al. 2014, tabelas 8–10)
  e contra o Zeit.
- **Desempenho**: tudo o que lê raster vai para segundo plano (estratos, valores
  dos mapas nos pontos, áreas mapeadas, recortes); os rótulos são gravados no
  GeoPackage numa thread, um segundo depois da última mudança; os recortes e a
  série dos próximos pontos são lidos antes de o usuário chegar a eles.

### IA: segmentação e classificação com redes neurais (fases 33–38, pedidas em 2026-10-22)
- **Objetivo**: segmentar e classificar séries temporais dentro do Janus, com
  os modelos que a literatura de sensoriamento remoto usa hoje (**TempCNN**,
  **L-TAE**, **Presto**, **U-TAE**), treinados com as amostras que o próprio
  Janus já produz (rótulos da interpretação, projetos de validação, pinos,
  camadas vetoriais com uma coluna de classe) e aplicados como as ferramentas
  do Zeit: uma tarefa em segundo plano cujo resultado vira camada e pode ir
  direto para a validação (fases 29–32), que mede a acurácia e a área.
- **Sem Python e só no Janus** (decidido em 2026-10-22): os modelos são
  escritos em Rust com o **Burn** (aprendizado profundo em Rust puro: treino
  com gradientes, backend `wgpu` na mesma GPU do mapa, DX12/Vulkan/Metal, sem
  CUDA; backend `ndarray` como reserva na CPU). O Burn **não** entra no
  `zeit-core`: o Zeit continua leve, e os módulos de IA ficam num crate do
  Janus (`janus-ml`). O SNIC, que já está no `zeit-core` (`snic::segment`),
  vem de lá.
  - Por que o Burn: o Candle e o ONNX Runtime aplicam modelos, mas não treinam
    (o ONNX Runtime traria ainda uma biblioteca nativa de dezenas de MB); o
    Burn treina e aplica, e importa pesos do PyTorch (`burn-import`), o que o
    Presto e os pesos do U-TAE pedem.
  - Risco: o Burn usa a sua própria versão do `wgpu` (via CubeCL), que pode
    não ser a do egui; então são dois `wgpu` no binário e dois dispositivos na
    mesma GPU. Medir o tamanho e a memória antes de seguir (fase 34).
  - **Medido em 2026-10-22** (um teste fora do repositório: um TempCNN do
    tamanho do sits treinado 20 passos e aplicado a 65 536 pixels): o Burn
    0.22.1 (CubeCL 0.11.3) usa o **wgpu 30.0.1**, o mesmo do egui, então há um
    só `wgpu` no binário; o `burn-wgpu` aceita um dispositivo já criado
    (`init_device(WgpuSetup)`), então o modelo pode rodar no dispositivo do
    mapa. Tamanho: 44 MB com o perfil `dist` (53 MB com o `release`), contra os
    27,8 MB do Janus em `release`: ~+35 MB no instalador. Memória: ~300 MB no
    pico. Velocidade: 65 536 pixels classificados em 0,05 s na GPU, 8,9 s na CPU
    (`flex`, Rust puro). Na 0.22 a API mudou: os modelos não têm mais o tipo do
    backend (`Tensor<3>`, `Device::wgpu(..)`, `device.autodiff()`), e o
    `ndarray` está obsoleto (o `flex` o substitui na CPU).
- **Ordem** (do mais simples e mais reaproveitável ao mais pesado): SNIC (33),
  a infraestrutura de treino e aplicação (34), TempCNN (35), L-TAE (36),
  Presto (37), U-TAE (38). Cada fase termina com o seu autoteste e uma
  conferência contra uma implementação de referência.

**Fase 33 — SNIC (segmentação em superpixels)**
- O `snic::segment` do `zeit-core` (Achanta & Süsstrunk 2017, porte do
  `snic.cpp`, os mesmos rótulos da implementação de referência). Como no
  `zeit.snic`: cada valor do pixel é um atributo (cada data, cada banda de cada
  data), então dois pixels se parecem quando as **trajetórias inteiras** se
  parecem (o `sits_segment` com o pacote R `snic`).
- Sementes pelas grades do R `snic` (`snic_grid` do Zeit: retangular,
  diamante, hexagonal, aleatória), portadas para Rust; a aleatória usa o
  `default_rng().choice` do numpy, que o Janus já reproduz (PCG64, fase 5).
- Parâmetros: espaçamento das sementes, compacidade (0,5 para refletância 0–1,
  como o sits), margem, tamanho do bloco (blocos em paralelo; segmentos não
  cruzam os blocos), dados ausentes.
- Saídas: o raster dos rótulos (camada categórica), a média de cada segmento
  por data e banda e os **polígonos** num GeoPackage (`snic_to_polygons`),
  abertos como camada vetorial: servem à interpretação por objeto, à extração
  de séries e à classificação por segmento (fase 34).
- Na interface: uma ferramenta do menu Tools, só raster (imagem inteira, área
  visível, ROI), com a estimativa de tempo e a tarefa em Tools → Tasks.
- Conferência: os mesmos rótulos e médias que o `zeit.snic` nas mesmas
  sementes (referências gravadas pela ponte, como as das fases 5 e 7).
- **Feito (2026-10-22)**: `janus-zeit/src/snic.rs`, a ferramenta `snic` do
  `tools.json` (categoria Segmentation, no fim da lista: as abas do dock guardam
  a ferramenta pelo índice). A janela é segmentada **uma faixa de blocos por
  vez** (os blocos de uma faixa em paralelo): como os segmentos não cruzam os
  blocos, os rótulos são os do `zeit.snic` na janela inteira com os mesmos
  blocos, e a memória é a de uma faixa (recusada acima de 4 GB, pedindo blocos
  menores). Atributos: a série mostrada ou todas as bandas de todas as datas
  (VRTs `b001`...); os buracos preenchidos no tempo como no SOM. Saídas: os
  rótulos em Int32 (-1 sem segmento; um tipo novo das saídas), mostrados com uma
  cor por segmento (hash multiplicativo sobre o Paired), a **série média** de
  cada segmento (da série mostrada; aberta como camada) e os polígonos
  (`GDALPolygonize`, 4-conexo: um polígono por segmento) com `supercells`, `x`,
  `y`, `n_pixels` e a média de cada atributo (até 1000 colunas). As referências
  não vêm da ponte (que nunca teve o SNIC), mas de `tools/zeit_snic_fixtures.py`
  (`snic_grid` e `run_snic` do Zeit, atributos preenchidos pelo `fill_gaps` da
  ponte); `tests/snic.rs` confere grades, rótulos, médias e polígonos bit a bit.
  A grade aleatória achou um estouro em `Pcg64::choice` (só em debug), corrigido.
  Self-test da interface: estágios 82–83.

**Fase 34 — Infraestrutura de aprendizado (`janus-ml`)**
- **Amostras de treino** de qualquer fonte que o Janus já tem: rótulos da
  interpretação (fase 21), projetos de validação (rótulo final ou de um
  intérprete), pinos com classe, camada vetorial com uma coluna de classe
  (pontos; polígonos amostrados por pixel ou pela média, ou segmentos do
  SNIC). O conjunto de classes é o "Label set" da interpretação.
- **Atributos**: a série da camada ativa no ponto (datas × bandas, ou um
  índice), lida em resolução total (cache da fase 13). Datas regulares para o
  TempCNN (interpolação dos buracos, como o sits exige cubos regulares); dia
  do ano para o L-TAE. Normalização por banda (quantis 2–98 % do treino, como
  o sits), gravada com o modelo.
- **Treino** numa tarefa (Tools → Tasks): divisão treino/validação
  estratificada por classe com semente, pesos de classe, parada antecipada,
  cancelamento; curvas de perda e acurácia no painel da ferramenta; matriz de
  confusão da validação ao fim.
- **Modelo em arquivo** (`.janusmodel`): os pesos do Burn e os metadados que a
  aplicação precisa conferir (arquitetura e hiperparâmetros, bandas e datas ou
  dias do ano esperados, normalização, classes e cores, amostras usadas,
  versão do Janus). Um modelo treinado numa série é aplicado em outra se as
  bandas e o calendário servem; o Janus diz o que não serve.
- **Aplicação** como um job do Zeit: imagem inteira, área visível ou ROI, em
  blocos lidos pelo `CubeReader` e enviados em lotes à GPU. Saídas: o mapa de
  classes (UInt8 com tabela de cores e nomes, camada categórica), a
  probabilidade da classe vencedora e a entropia (incerteza), que também
  servem de estrato na validação.
- Desempenho: lotes do tamanho da memória da GPU (medida no início), leitura
  da próxima faixa enquanto a GPU processa a atual, CPU se não houver GPU.

- **Feito (2026-10-22)**: o crate `janus-ml` (Burn 0.22, `wgpu` e `flex`) e
  Tools → *Classify with deep learning* (`janus-app/src/ml.rs`). Amostras das
  quatro fontes (os polígonos: o centro, cada pixel até um limite, ou a média,
  o que serve aos segmentos do SNIC); os valores de cada data (a série mostrada
  e as bandas, com a banda de qualidade), os buracos preenchidos no tempo, a
  normalização do sits (q02–q98, limitada a 0,0001–1). Treino numa tarefa de
  Tools → Tasks com as curvas e a matriz de confusão na janela; fica o modelo da
  menor perda de validação. Com poucas amostras o lote diminui até haver 8
  lotes por época: com menos, as estatísticas da normalização em lote não se
  formam e o modelo classifica tudo igual (é o que o `sits_lighttae` faz nas 128
  amostras de Rondônia: 23 % no teste). O `.janusmodel`: cabeçalho JSON e os
  pesos em SafeTensors. A aplicação lê faixas de linhas (a próxima enquanto a
  GPU classifica a atual) e escreve classe (Byte, cores e nomes no arquivo),
  probabilidade e entropia normalizada, abertas como camadas de resultado. Os
  modelos rodam num dispositivo do Burn na mesma GPU (não o do egui: compartilhar
  é possível, `init_device(WgpuSetup)`, mas não foi preciso). Self-test da
  interface: estágios 84–86 (pinos → treino → aplicação).

**Fase 35 — TempCNN**
- Pelletier et al. (2019): três convoluções 1D sobre o tempo (64 filtros,
  núcleo 5, normalização em lote, ReLU, dropout 0,2), densa de 256, softmax;
  os padrões do `sits_tempcnn`. Série regular de comprimento fixo.
- Conferência: as mesmas amostras públicas do sits (p. ex.
  `samples_matogrosso_mod13q1`) treinadas no Janus e no `sits_tempcnn`, com
  acurácia equivalente em validação cruzada (não bit a bit: geradores e
  frameworks diferentes).
- **Feito (2026-10-22)**: `janus-ml/src/tempcnn.rs`, a arquitetura atual do
  `sits_tempcnn` (núcleos 3, não 5; densa com normalização em lote e dropout
  0,5; AdamW 5e-4, decaimento 0,95 por época). O `samples_matogrosso_mod13q1`
  está no `sitsdata`, que não estava instalado; a conferência usa as amostras do
  próprio sits (`samples_modis_ndvi`, 1218 amostras; `samples_l8_rondonia_2bands`),
  80/20 estratificado, 3 sementes (`tools/ml_sits_reference.R`,
  `janus-ml/tests/sits.rs`, `--ignored`). Acurácia no teste: MODIS, Janus 0,870
  e sits 0,870; Rondônia, Janus 0,844 e sits 0,698. Na GPU, 2–3 s por treino
  (o sits, na CPU: 20–30 s).

**Fase 36 — L-TAE (Lightweight Temporal Attention Encoder)**
- Garnot & Landrieu (2020): atenção temporal leve com codificação posicional
  pelo dia do ano, então aceita datas irregulares e séries de comprimentos
  diferentes; por pixel (`sits_lighttae`). Os padrões do sits.
- Conferência como a da fase 35, contra o `sits_lighttae`.
- **Feito (2026-10-22)**: `janus-ml/src/ltae.rs`, o `sits_lighttae` (MLP por
  data, normalização sobre (d_model, datas), a codificação posicional dos dias
  desde a primeira data, 16 cabeças com a consulta mestra aprendida, o
  decodificador com BN e ReLU até nas saídas, como o sits). Como no sits, o
  modelo tem o número de datas do treino (a normalização da convolução depende
  dele): aplica-se a séries com o mesmo número de datas. Acurácia no teste:
  MODIS, Janus 0,883 e sits 0,873; Rondônia, Janus 0,854 e sits 0,229.

**Fase 37 — Presto (modelo pré-treinado)**
- Tseng et al. (2023, NASA Harvest): transformer pequeno (~0,4 M parâmetros)
  pré-treinado em séries mensais de Sentinel-1, Sentinel-2, ERA5, SRTM e
  Dynamic World, com máscaras para o que falta. Pesos oficiais (PyTorch)
  convertidos pelo `burn-import`.
- Entradas a partir da série aberta: bandas pelos papéis do Janus
  (`guess_band_roles`) e escalas, composição mensal (12 passos), latitude e
  longitude do pixel, o resto mascarado.
- Dois usos: (a) **embeddings**: o codificador dá um vetor por pixel e ano,
  aberto no painel Embeddings como os do AlphaEarth e do TESSERA (visões,
  similaridade, mudança); (b) **ajuste fino** de uma cabeça de classificação
  com poucas amostras (infraestrutura da fase 34).
- Conferência: os embeddings do Janus contra os do código oficial em entradas
  de exemplo, até a tolerância de float32 (as referências gravadas uma vez,
  para os testes).

- **Feito (2026-10-22)**: `janus-ml/src/presto.rs`, o codificador como o
  `zeit.ai.presto` o porta (os nomes dos pesos dos autores), lido do `.pt`
  oficial pelo `PytorchStore` do Burn (sem o `burn-import`: o Burn 0.22 lê o
  PyTorch direto). Os pesos baixados uma vez pelo `/vsicurl/` do GDAL (como os
  embeddings), conferidos pelo SHA-256 (o do Zeit; um SHA-256 próprio em
  `fetch.rs`), ou de `JANUS_WEIGHTS` / do cache do Zeit. Os tokens do Dynamic
  World ficam de fora (o Janus não o tem, e mascarados não mudam nada), e a
  atenção mascara as chaves em vez de ordenar e cortar os tokens: o mesmo
  resultado. Entradas: bandas pelos nomes (os aliases do Zeit) e papéis, as
  unidades pelos quantis, **composições mensais de um ano** (a mediana de cada
  mês) ou as datas da série (até 24), lat/lon de cada pixel. Conferência: os
  embeddings do Janus e os do PyTorch do Zeit nas mesmas séries brutas diferem
  em até 4×10⁻⁶ (CPU e GPU). (a) *Make the embeddings*: GeoTIFF de 128 bandas
  Int16 × 0,0001 com a etiqueta `ZEIT_EMBEDDING`, aberto como camada; (b) a
  arquitetura `Presto` no treino: o codificador congelado e uma cabeça linear
  (os padrões do `zeit.ai.train`). O ajuste fino do codificador inteiro fica
  para depois.

**Fase 38 — U-TAE (segmentação espaço-temporal)**
- **Feito (2026-10-22)**: `janus-ml/src/utae.rs` (a rede, com os nomes do
  `utae-paps`: os pesos dos autores entram como são, os índices dos
  `Sequential` renomeados) e `dense.rs` (recortes, padronização, treino,
  janelas). Pesos do PASTIS: a dobra 1 do zip do Zenodo 5172293 (13 MB, lida de
  dentro do zip remoto pelo `/vsizip//vsicurl/`, SHA-256 conferido; o Zenodo
  recusa pedidos sem `User-Agent`, que o Janus passa a mandar). Conferência: com
  esses pesos, os escores do Janus e os do `zeit.ai.utae` (porte camada a camada
  do oficial) nos mesmos recortes (um com datas sem observação) diferem em até
  6×10⁻⁵ em escores de até 18 (CPU e GPU); não com um recorte do PASTIS (29 GB),
  mas com recortes inventados nos mesmos pesos. A interpolação bilinear da
  atenção é feita com seleções e pesos (o backend wgpu do Burn não tem o seu
  gradiente). Rótulos densos: os pixels dos polígonos (ou pontos e pinos, um
  pixel cada), ou um mapa de classes já no mapa, opcionalmente só dentro da ROI;
  recortes de 32/64/128 px sobrepostos pela metade sobre os rótulos; a perda só
  nos pixels rotulados; Adam 1e-3, lotes de 4 (os do autor). A aplicação em
  janelas sobrepostas por um quarto, a média das probabilidades; as posições
  das datas são as da série em que se aplica. Self-test da interface: estágios
  87–89 (o U-TAE aprende o mapa do TempCNN numa ROI e a classifica).
- Garnot & Landrieu (2021, PASTIS): U-Net com atenção temporal (L-TAE) no
  gargalo; classifica recortes inteiros (p. ex. 128 × 128 pixels × datas ×
  bandas), então usa a vizinhança além do pixel (as bordas dos talhões).
- Treino com rótulos densos (raster de classes, polígonos rasterizados, ou o
  mapa de classes de outra ferramenta corrigido); aplicação em janelas
  deslizantes com sobreposição, mediando as bordas. Pesos do PASTIS
  (Sentinel-2, culturas na França) como ponto de partida para o ajuste fino.
- O mais pesado em memória de GPU: tamanho do recorte e do lote escolhidos
  pela memória medida.
- Conferência: as saídas do Janus contra as da implementação oficial num
  recorte do PASTIS, até a tolerância de float32.

### Raster pelo GDAL e análise de séries (fases 39–47, planejadas em 2026-10-25)

Levantamento pedido depois da fase 13 do plano de ferramentas (STAC). Só entram
as ideias de encaixe **alto** ou **muito alto** no perfil do Janus (séries,
mudança, validação). Ficaram de fora, por encaixe médio: camadas OGC
(WMS/WFS/OGC API), comparação com alertas oficiais (DETER, GLAD, RADD), modo em
lote sem janela, gráficos em SVG/PDF; por puxar para SIG: terreno (hillshade,
declividade), curvas de nível, pansharpening, edição de vetores.

**Por que é barato pelo GDAL:** o Janus já leva a biblioteca inteira (todos os
drivers, o PROJ) e já chama `GDALWarp` (VRTs reprojetados da fase 13, em
`stac_vrt.rs`) e `GDALTranslate` (download em COG, com progresso, cancelamento
e `.part` renomeado). As funções que faltarem nas bindings do `gdal-sys`
(`GDALPolygonize`, `GDALRasterize`, `GDALBuildVRT`...) são declaradas à mão em
`janus-gdal`, como `CPLHTTPFetch`. Nenhuma dependência nova, binário do mesmo
tamanho. O trabalho está na interface e na integração: janela, tarefa em
Tools → Tasks (o esquema do `EmbDownload`/`zeit::Job`), resultado aberto como
camada, séries tratadas data a data.

**Regras de sempre:** testes em arquivos locais gerados no próprio teste (como
`tests/stac_local.rs`); comparar com o original (CLI do GDAL, Python/R) em
resultado **e em tempo** (`benchmarks/vs_originals`); um guia no site com
capturas tiradas pelo Janus em dados reais; `--selftest-ui` cobrindo a janela
nova.

#### Ordem e dependências

| Fase | Conteúdo | Encaixe | Esforço | Depende de |
|---|---|---|---|---|
| 39 | Calculadora de bandas e biblioteca de índices | muito alto | médio | — |
| 39b | Calculadora temporal (o tempo como eixo da expressão) | muito alto | médio/grande | 39 (analisador), 40 (blocos pixels × datas) |
| 40 | Regularização e preenchimento de lacunas da série | muito alto | médio | — |
| 41 | Poligonizar mapas de mudança e de classes | muito alto | pequeno | — |
| 42 | Área de mudança e de classes por data | alto | pequeno/médio | 41 (área do pixel) |
| 43 | Reprojetar, reamostrar, recortar, alinhar à grade | alto | médio | — |
| 44 | Rasterizar vetores na grade da série | alto | pequeno | — |
| 45 | Estatística zonal no tempo | alto | médio | 44, 42 |
| 46 | Montar uma série e salvar a série | alto | pequeno/médio | 43 |
| 47 | Sentinel-1 (radar) pelo STAC | alto | médio | 39, 40 |

#### Fase 39 — Calculadora de bandas e biblioteca de índices
- **Por quê:** numa série STAC (ou qualquer série de várias bandas por data) só
  dá para ver uma banda ou a diferença normalizada de duas (NDVI, NDMI, NBR).
  EVI, SAVI, NDRE, MNDWI, NDFI fora do CODED... pedem uma expressão.
- **Biblioteca:** os índices do *Awesome Spectral Indices* (JSON com fórmula e
  bandas por papel: `N`, `R`, `G`, `B`, `S1`, `S2`, `RE1`...; licença MIT),
  embutido; as bandas ligadas pelos papéis que o `roles.rs` já reconhece
  ("Red (B04)", "NIR", "SWIR 1"). No painel Display, uma lista com busca
  ("EVI — Enhanced Vegetation Index"); só os índices cujas bandas a série tem.
- **Expressão livre:** `(B8 - B4) / (B8 + B4)`, `2.5 * (N - R) / (N + 6*R - 7.5*B + 1)`,
  com nomes de banda, papéis, constantes, `+ - * / ^`, `sqrt`, `log10`, `abs`,
  `min`, `max`, `where(c, a, b)`. Analisador próprio pequeno → bytecode avaliado
  sobre fatias `f32` no leitor (`reader.rs`, onde hoje sai a diferença
  normalizada), depois da escala/offset e antes da máscara de qualidade: vale
  para o overview, os tiles, a série de um pixel, a ROI e as ferramentas do
  Zeit sem mudar mais nada. `BandSelection` ganha a expressão (no lugar de
  `band`/`nd_band` quando usada) e entra na chave do cache.
- **Entre datas:** a diferença para uma data ou para a anterior já existe (modo
  Δ, na GPU); dNBR = Δ do NBR. Não duplicar.
- **Teste/comparação:** índices contra o `spyndex` (Python, mesma biblioteca)
  numa série sintética; tempo do overview com expressão contra NDVI.
- **Saída:** a série com o índice como camada; Copy Python com a fórmula.

#### Fase 39b — Calculadora temporal
- **Por quê:** a calculadora do QGIS é álgebra pixel a pixel entre camadas
  soltas (`"a@1" - "b@1"`): não conhece o tempo, grava um arquivo inteiro antes
  de mostrar algo. O ArcGIS Pro tem ferramentas multidimensionais (Aggregate
  Multidimensional Raster, Find Argument Statistics, Generate Multidimensional
  Anomaly), mas cada uma é uma ferramenta, não se compõem numa expressão. Earth
  Engine e openEO compõem `reduce`/`apply_dimension`, mas por código ou grafo,
  num servidor. Falta uma linguagem curta em que o tempo é de primeira classe,
  avaliada ao vivo e localmente, com o gráfico do pixel ao lado.
- **A linguagem** (a da fase 39, mais o eixo do tempo):
  - por data: `ndvi = (N - R) / (N + R)` (fase 39);
  - série → imagem: `max(ndvi)`, `median`, `std`, `count(valid)`;
    `argmax(ndvi)` dá a **data** do máximo;
  - recorte por calendário: `median(ndvi[2019-06 .. 2019-09])`;
  - série → nova série: `max(ndvi) by year`, `mean(ndvi) by month` (datas novas);
  - janela móvel em dias, não em índices: `mean(ndvi, 90d)`;
  - defasagem: `ndvi[-1]` (a observação anterior), `lag(ndvi, 1y)` (o valor de
    um ano antes, a data mais próxima dentro de uma tolerância);
  - anomalia contra a climatologia: `anomaly(ndvi, base=2015..2019, by=month)`
    (z-score; `by=doy` com janela);
  - eventos: `first(t where ndvi < 0.3 and t > 2020)` (data do primeiro),
    `count(ndvi < 0.3)`, `longest(ndvi < 0.3)` (maior sequência, em dias),
    `persist(ndvi < 0.3, 3)` (abaixo em 3 observações seguidas).
- **Tipos com forma e unidade:** `Série` ou `Imagem`; número, bool, data,
  duração. `argmax` sai como camada de datas (legenda de datas, como os anos
  de quebra do LandTrendr); `by year` sai como série. Erros enquanto se digita,
  apontando a coluna ("soma de uma série com uma data").
- **Ausência explícita:** a observação mascarada pela qualidade não existe (não
  é zero nem NaN que contamina): as reduções a pulam, `lag` e as janelas usam
  as datas reais de uma série irregular, `count(valid)` diz quantas sobraram.
- **Ao vivo e progressiva:** avaliada no leitor na resolução do overview; uma
  redução se atualiza na tela à medida que as datas chegam ("máximo até
  agora"), em vez de esperar as 107 datas. Resolução cheia nos tiles visíveis
  e na tarefa de gravação.
- **No gráfico:** no cursor (e nos pinos, na ROI), a série da expressão e a de
  cada subexpressão (clicar num trecho da expressão); o porquê do valor de um
  pixel: o `first(...)` caiu em tal data porque o NDVI passou de 0.31 a 0.28.
- **Vale para o Janus inteiro:** o resultado é uma camada como as outras; uma
  série da expressão alimenta o BFAST, o BEAST, a ROI, Classes > Flows, a
  exportação. Expressões salvas na sessão e numa lista de favoritas.
- **Como:** analisador Pratt próprio (o da fase 39) → AST → verificação de tipo
  e forma → plano: trechos por data fundidos num bytecode sobre fatias `f32`
  de ~4096 (interpretação diluída, perto do nativo; ou WGSL para a exibição,
  onde o modo Δ já roda) e operadores temporais (`reduce`, `group`, `window`,
  `scan`, `lag`) como nós. Execução em blocos pixels × datas com o tempo
  contíguo por pixel (o layout da fase 40); grupos de calendário (data → ano,
  mês, estação) calculados uma vez por série, não por pixel; janelas móveis por
  somas prefixadas ou deque monotônico (O(n)); rayon por bloco. O hash da
  expressão entra na chave do cache.
- **Teste/comparação:** cada operador contra o xarray (`groupby("time.year")`,
  `rolling` por tempo, `resample`, `idxmax`) numa série sintética irregular com
  lacunas, em resultado e em tempo (`benchmarks/vs_originals`); tempo do
  overview com uma redução contra o NDVI.
- **Saída:** a imagem ou a série como camada; gravação em COG (uma por data
  numa pasta que abre como série, ou uma imagem); *Copy Python* com o
  equivalente em xarray.

#### Fase 40 — Regularização e preenchimento de lacunas
- **Por quê:** a série do STAC é irregular (107 datas em 5 anos no guia, com
  buracos de nuvem); BFAST, BEAST, fenologia e as redes (TempCNN, L-TAE em
  parte) pedem passo regular. Hoje a suavização só existe no gráfico.
- **O quê:** Tools → Regularize series: passo (8, 16 dias, mensal, anual ou
  um número de dias), método por período (mediana, medoide entre as bandas,
  como `zeit.regularize_time_series`; ou a observação mais limpa) e
  preenchimento dos períodos vazios (nenhum, linear entre vizinhos, Whittaker
  com λ, limite de lacuna em dias). Máscara de qualidade aplicada antes.
- **Como:** tarefa em blocos de linhas (todas as datas de um bloco na memória),
  em paralelo; grava um COG por data regular numa pasta que abre como série
  (o nome do arquivo é a data). Medoide e Whittaker do `zeit-core` se
  existirem lá; senão, portados.
- **Teste/comparação:** contra `zeit.regularize_time_series` (mediana e medoide)
  e o `sits_regularize` do R em resultado e tempo; preenchimento contra o
  `whittaker` do Zeit.
- **Feito (2026-10-28):** `crates/janus-zeit/src/regularize.rs` (medoide portado do
  `zeit_core::medoid`, Whittaker de `zeit_core::whittaker::smooth_into` por pixel,
  nos threads do Janus, não em todos os núcleos), `regularize_ui.rs`;
  `tools/bench_regularize_vs_zeit.py` → `bench/regularize-vs-zeit.json`. Série de
  64 datas irregulares, 1024², 8 threads: mediana Zeit 32 s × Janus 3,2 s (com os
  72 COGs gravados); o medoide do Zeit em memória (1,5 s) é mais rápido que o Janus
  gravando (1,8 s), mas Zeit + gravar os COGs leva 11,5 s. O tempo do Janus é quase
  todo o driver COG (2 s de 3 s).

#### Fase 41 — Poligonizar mapas de mudança e de classes
- **Por quê:** o produto que o usuário entrega: polígonos de desmatamento com
  ano e área, como os do PRODES, a partir do mapa de qualquer ferramenta
  (ano da perda do LandTrendr, data da quebra do CCDC, classes).
- **O quê:** no menu de uma camada de resultado ou categórica, *Polygonize...*:
  valor/classe por polígono, conectividade 4 ou 8, área mínima (a peneira do
  pós-processamento da fase 7 antes), simplificação opcional (tolerância em
  m), atributos: valor, nome da classe, data, **área em ha**, perímetro, e a
  média de outra camada no polígono (a magnitude, por exemplo). Saída em
  GeoPackage, aberta como camada vetorial.
- **Como:** `GDALPolygonize` (máscara: os pixels com valor), depois OGR para os
  atributos; área geodésica (`OGR_G_GeodesicArea`, GDAL ≥ 3.9) ou da
  projeção quando for de área igual.
- **Teste/comparação:** contra `gdal_polygonize` (mesmos polígonos) e
  `rasterio.features.shapes` em tempo.
- **Feito (2026-10-28):** `crates/janus-zeit/src/polygonize.rs` (rótulos das manchas,
  `GDALPolygonize` deles, área e perímetro pelo geographiclib sobre os anéis
  transformados de uma vez: o `OGR_G_GeodesicArea` monta uma transformação por
  chamada e levava 13 s contra 1,2 s), `polygonize_ui.rs`;
  `tools/bench_polygonize_vs_gdal.py` → `bench/polygonize-vs-gdal.json`. Classes
  2048² (11 732 polígonos): Janus 1,15 s, `gdal_polygonize` 0,75 s, shapes 0,67 s,
  shapes + Geod 2,0 s; perda 4096² (45 711): 1,48 s, 1,43 s, 1,32 s, 3,3 s.

#### Fase 42 — Área de mudança e de classes por data
- **Por quê:** "quanto desmatou por ano, em ha?": a área mapeada (contagem de
  pixels × área do pixel), ao lado da área ajustada da validação.
- **O quê:** no painel Analysis, Classes: a área (ha, km², %) de cada classe a
  cada data, e de um mapa de datas de mudança por ano, em barras, com CSV; na
  ROI ou na camada toda; em resolução total (não no overview), numa tarefa.
- **Como:** área do pixel correta: constante numa projeção de área igual; por
  linha (geodésica) em coordenadas geográficas; fator de escala da projeção
  (`proj_factors`) nas demais (UTM: erro < 0,1%, mas informado).
- **Teste:** área de um retângulo conhecido em EPSG:4326 e em UTM contra a
  área geodésica; contagens contra a passada dos estratos da validação.
  Ligação com a validação: "área mapeada" aqui, "área ajustada ± IC" lá.
- **Feito (2026-10-28):** `crates/janus-zeit/src/areas.rs` (`PixelAreas`: a área
  geodésica de até 129 × 129 pixels da janela, cantos transformados de uma vez e
  medidos pelo geographiclib, interpolada entre eles; contagens nos threads de
  processamento), `areas_ui.rs`; `tools/bench_areas_vs_terra.py` →
  `bench/areas-vs-terra.json`. 8 datas de 4096² em UTM: Janus 0,39 s, terra 187 s
  (`transform = TRUE`), numpy × área nominal 1,5 s; 8 datas de 4096² em lon/lat:
  0,38 s, 1,1 s, 1,5 s; anos de perda 8192 × 4096 por ano: 0,17 s, 373 s, 0,21 s.
  Contagens iguais às do numpy. No mapa de anos (que cruza o meridiano central) o
  terra fica 3e-4 abaixo; o fator de área do PROJ pixel a pixel dá o valor do
  Janus (900,3431 m² por pixel em 2013, 900,3506 em 2010).

#### Fase 43 — Reprojetar, reamostrar, recortar, alinhar à grade
- **Por quê:** combinar MapBiomas, PRODES e a série na mesma grade antes de
  validar, treinar ou comparar; recortar uma série grande para uma área.
- **O quê:** Tools → Raster → Reproject / Resample / Clip: CRS de destino (EPSG,
  o de outra camada, **ou a grade de outra camada**: mesmo CRS, origem, pixel
  e extent), tamanho do pixel, reamostragem (nearest, bilinear, cubic,
  average, **mode** padrão para categóricas, min, max, med), área (camada,
  visível, ROI, polígono de uma camada vetorial como recorte), nodata, tipo,
  formato (COG ou GeoTIFF). Séries data a data numa pasta; opção **virtual**
  (VRTs reprojetados, sem gravar pixels, pronta na hora, como na fase 13).
- **Como:** `GDALWarp` (`-t_srs -tr -te -r -cutline -multi -wo NUM_THREADS`),
  progresso pelo callback; tarefa como o download do STAC.
- **Teste/comparação:** contra `gdalwarp` na linha de comando (bit a bit) e o
  tempo contra ele e o `rioxarray.reproject`.
- **Feito (2026-10-28):** `crates/janus-zeit/src/warp.rs` (`GDALWarp` com as opções
  do `gdalwarp` montadas por `WarpOptions::args`, progresso e cancelamento pelo
  callback; arquivo a arquivo nos threads de processamento), `warp_ui.rs`;
  `tools/bench_warp_vs_gdalwarp.py` → `bench/warp-vs-gdalwarp.json` (ambiente geo,
  GDAL 3.11.5 dos dois lados). 8192² de 30 m: para EPSG:4326 bilinear em COG Janus
  2,13 s, `gdalwarp` 2,09 s, rioxarray 5,2 s; para 90 m por mode 0,38 / 0,39 /
  0,72 s; janela para EPSG:3857 cúbica 0,12 / 0,14 s; VRT 0,03 / 0,06 s. Iguais bit
  a bit ao comando. O rioxarray na mesma grade: mode igual; bilinear difere na
  mediana 3e-4 (o reproject do rasterio não alarga o núcleo ao reduzir, como o
  gdalwarp) e põe NaN fora da imagem onde o gdalwarp põe 0.

#### Fase 44 — Rasterizar vetores na grade da série
- **Por quê:** máscaras (UCs, TIs, imóveis do CAR), estratos da validação a
  partir de polígonos, amostras de treino de polígonos, e a base da fase 45.
- **O quê:** no menu de uma camada vetorial, *Rasterize on the series' grid*:
  queimar um atributo (classe, número), o índice do elemento ou 1/0;
  *all touched* ou o centro do pixel; resultado como camada (categórica com os
  nomes quando o atributo é texto) e utilizável como máscara do escopo das
  ferramentas do Zeit.
- **Como:** `GDALRasterize` na grade da camada ativa (CRS, origem, pixel).
- **Teste/comparação:** contra `gdal_rasterize` e `rasterio.features.rasterize`.
- **Feito (2026-10-28):** `crates/janus-zeit/src/rasterize.rs` (os elementos lidos e
  transformados para o CRS da grade, `GDALRasterizeGeometries` em faixas de linhas
  na memória — no máximo 256 MB — gravadas no GeoTIFF: queimar direto no GeoTIFF passa
  pelo cache de blocos do GDAL e é 2 a 30× mais lento, também no `gdal_rasterize`),
  `rasterize_ui.rs`; a máscara das ferramentas (`JobSpec.mask`, *Only where X is not
  0* sob o escopo: pixels 0 ou sem valor ficam de fora). `tools/bench_rasterize_vs_gdal.py`
  → `bench/rasterize-vs-gdal.json` (os polígonos da fase 41, ambiente geo): iguais
  pixel a pixel ao `gdal_rasterize` com o mesmo tipo e ao `rasterio.features.rasterize`
  nos 4 casos, e a queima pelo valor devolve o mapa poligonizado. 11 732 polígonos em
  2048² Int32: Janus 0,68 s, `gdal_rasterize` 2,69 s (1,1 s em Float64), rasterio
  2,6 s (+0,8 s para ler os elementos); *all touched* 0,70 / 2,74 / 2,6 s; máscara
  Byte 0,65 / 0,72 / 2,6 s; 45 711 polígonos em 4096² Int32 0,29 / 9,6 / 1,6 s.

#### Fase 45 — Estatística zonal no tempo
- **Por quê:** a pergunta mais comum no Brasil: "quanto mudou neste imóvel,
  município, UC, ano a ano?". Hoje a extração por vetores dá a série média de
  cada polígono (contínua); falta a área por classe e por ano de mudança.
- **O quê:** no menu de uma camada vetorial, *Zonal statistics over time*:
  para séries contínuas, média, mediana, p10–p90 e n válidos por data; para
  categóricas, a área de cada classe por data e as transições entre duas
  datas; para mapas de datas de mudança, a área por ano. Tabela longa ou larga
  (CSV, GeoPackage com os atributos de volta nos polígonos), e o gráfico do
  polígono selecionado no painel Analysis.
- **Como:** os índices dos elementos rasterizados uma vez (fase 44), uma
  passada por data acumulando contagens por (elemento, classe) em paralelo;
  área do pixel da fase 42. Cobertura parcial dos pixels (estilo
  `exactextract`) como opção depois.
- **Teste/comparação:** contra `exactextract` e `rasterstats` (resultado com
  centro do pixel e tempo).
- **Feito (2026-10-28):** `crates/janus-zeit/src/zonal.rs` (os números dos elementos
  queimados uma vez nas faixas da fase 44 e uma contagem por MERGE_ALG=ADD: um pixel em
  vários elementos conta em cada um, como no rasterstats e no exactextract, os elementos
  sobre esses pixels queimados um a um na sua extensão; uma passada por data em blocos
  de linhas nos threads de processamento; percentis lineares do numpy; área de cada
  pixel da fase 42; transições entre duas datas; GeoPackage com as colunas de volta nos
  polígonos), `zonal_ui.rs` (janela no menu da camada vetorial, aba Analysis > Zonal
  que segue o elemento escolhido na tabela de atributos). `tools/bench_zonal_vs_rasterstats.py`
  → `bench/zonal-vs-rasterstats.json`: 4096² em UTM, 8 datas, 2000 células de Voronoi e
  100 círculos sobrepostos (327 975 pixels em mais de uma zona). Valores: Janus 1,8 s,
  `rasterstats` 62 s, iguais à precisão simples (média 1,7e-7, p90 2,5e-6; n, mínimo,
  máximo e desvio iguais); classes: 1,3 s contra 39 s, contagens iguais em todas as
  zonas e datas; `exactextractr` (R, cobertura parcial dos pixels) 20 s nas
  estatísticas e 7 s nas frações de classes, médias a 1,9e-4 (mediana) e 2,5e-3 (p99)
  das do centro do pixel.

#### Fase 46 — Montar uma série e salvar a série
- **Montar:** File → Build series...: arquivos soltos agrupados por data (a
  data lida do nome, como na abertura), bandas separadas empilhadas num VRT
  por data (`GDALBuildVRT -separate`), tiles da mesma data mosaicados; prévia
  das datas e das bandas antes; uma pasta de VRTs (na hora) ou de COGs.
- **Salvar:** File → Save series as...: a série ativa (bandas cruas, ou o
  índice com a máscara aplicada) num **COG multibanda** (uma banda por data,
  com a data na descrição: abre de volta como série) ou em **NetCDF CF /
  Zarr** com o eixo de tempo (API multidimensional do GDAL); a área (camada,
  visível, ROI) e o recorte da fase 43.
- **Teste:** ida e volta (montar → abrir → salvar → abrir) com as mesmas datas
  e valores; o NetCDF lido pelo `xarray`.
- **Feito (2026-10-28):** `crates/janus-zeit/src/series_io.rs` (montar: a data do
  nome, georreferência, grade sem rotação e um CRS conferidos em cada arquivo; a chave
  de cada arquivo sem a data separa bandas e tiles, os tiles agrupados pela extensão,
  as bandas em ordem natural, a assinatura da maioria das datas; a grade é a união na
  menor célula; `GDALBuildVRT` por banda com `-te`/`-tr` e depois `-separate`, as
  descrições das bandas no VRT; COGs pela escrita da fase 40. Salvar: blocos de linhas
  lidos nos threads; COG multibanda com a data na descrição de cada banda, ou NetCDF 4
  / Zarr v2 pela API multidimensional do GDAL com time/y/x (lat/lon em graus),
  coordenadas e atributos CF, Float32 com NaN, blocos 1 × 512 × 512, deflate no NetCDF
  e Blosc LZ4 no Zarr, como o `xarray`), `series_ui.rs` (File → Build series... e Save
  series as..., também na paleta). `tools/bench_series_io.py` → `bench/series-io.json`:
  24 datas × 2 bandas × 4 tiles de 1024² Int16 (192 arquivos). VRTs: Janus 0,59 s
  (0,22 s de plano) contra 3,0 s de `gdalbuildvrt` pelos mesmos passos, 0 valores
  diferentes; COGs: 4,0 s contra 10,0 s de `gdal_translate` data a data, iguais.
  Salvar as 24 datas de 2048²: NetCDF 5,7 s contra 9,8 s do `xarray.to_netcdf`
  (zlib), Zarr 1,07 s contra 2,24 s do `to_zarr`, COG 4,4 s contra 3,7 s do
  `rioxarray` (o de Janus com preditor, 19% menor); o `xarray` lê o NetCDF e o Zarr de
  Janus com os mesmos valores e datas.

#### Fase 47 — Sentinel-1 (radar) pelo STAC
- **Por quê:** o radar enxerga através das nuvens: na Amazônia, onde o óptico
  falha meses seguidos, é o que dá uma série densa de desmatamento.
- **O quê:** a coleção `sentinel-1-rtc` do Planetary Computer (γ⁰ VV e VH já
  com correção de terreno; conferir o acesso com o token SAS) na janela do
  STAC; filtro por **órbita** (ascendente/descendente, órbita relativa:
  misturar geometrias cria degraus falsos); exibição em **dB**
  (`10·log10`, pela calculadora da fase 39), razão VH/VV; filtro de speckle
  temporal (multitemporal de Quegan) ou espacial (Lee) como opção de leitura;
  sem banda de qualidade (nenhuma máscara de nuvem).
- **Depois:** regularizar (fase 40) para as ferramentas de passo regular;
  CUSUM e BEAST no dB funcionam como estão.
- **Teste/comparação:** os valores em dB contra o `stackstac` + `numpy` no
  mesmo item; uma área de desmatamento conhecido no guia.
- **Feito (2026-10-29):** `crates/janus-cube/src/stac.rs` (a coleção
  `sentinel-1-rtc` no Planetary Computer, bandas VV e VH; `sat:orbit_state` e
  `sat:relative_orbit` lidos; `orbits` agrupa as cenas por passagem, a de mais cenas
  primeiro; sem filtro de nuvens; uma `proj:transform` que não aponta para o norte não
  é confiada: os itens do RTC desde outubro de 2024 dão a grade de cabeça para baixo e
  224 km fora, com os arquivos certos, e a grade passa a ser lida do arquivo),
  `calc/indices.rs` (VVdB, VHdB e VHVVdB ao lado dos índices de radar da biblioteca),
  `crates/janus-zeit/src/speckle.rs` (Quegan multitemporal e Lee com L looks; janelas
  cortadas nas bordas, só os pixels com valor, somas por colunas e linhas; em blocos de
  linhas com as margens nos threads; um COG por data), `speckle_ui.rs` (Tools → Speckle
  filter, também na paleta), na janela do STAC a escolha da **passagem** e a série aberta
  em dB (o `EmbDownload` leva a seleção de bandas); guia `site/stac.html` seção 09.
  `tools/bench_s1_vs_stackstac.py` → `bench/s1-vs-stackstac.json`: o quadrado do guia em
  Rondônia, 2024, 24 cenas da passagem descendente 83, 877 × 886. VV em dB lido inteiro
  em 3,9 s, igual ao `stackstac` + `numpy` em todos os 18,6 milhões de pixels e ao
  `rasterio` numa cena (diferença 0); o `stackstac` levou 5,0 s. Speckle 7 × 7 nas 24
  datas e 2 bandas: Quegan 1,7 s (com os COGs) contra 2,1 s do `scipy.ndimage` só na
  conta, Lee 1,7 s contra 2,3 s, a 1,3e-7 e 2,4e-7. O desmatamento: manchas de 10–12 ha
  (62,966° O, 9,982° S) com VH em −13 dB até maio e −20 dB em setembro.

### Interface: trabalho do dia a dia (fases 48–55, pedidas em 2026-10-28)

Levantamento do que faltava na interface depois da 1.4.1. Ordem: primeiro o
que é pequeno e independente; o projeto salvo e o desfazer por último, porque
guardam o que as outras fases criam (grupos, mistura, vistas favoritas,
proveniência). Cada fase com `--selftest-ui` cobrindo o que é novo.

| Fase | Conteúdo | Esforço | Depende de |
|---|---|---|---|
| 48 | Barra de status e avisos | pequeno | — |
| 49 | Paleta de comandos | pequeno/médio | — |
| 50 | Painel Layers: mistura, grupos, copiar estilo, estilos salvos | médio | — |
| 51 | Navegação: ir para coordenada, vistas favoritas, minimapa, lupa | médio | — |
| 52 | Proveniência de cada resultado | médio | — |
| 53 | Prévia de uma ferramenta num recorte | pequeno/médio | 52 |
| 54 | Projeto: salvar, abrir, reabrir a última sessão | grande | 50, 51, 52 |
| 55 | Desfazer global | médio | 54 |

#### Fase 48 — Barra de status e avisos
- **Barra de status** no pé da janela, sempre à vista (a linha de status sob o
  mapa passa para ela): à esquerda, o pixel (coluna, linha), as coordenadas no
  CRS da camada e em lon/lat (WGS 84), o valor; no meio, o CRS (EPSG) e a
  escala (1:N na tela e metros por pixel de tela); à direita, as tarefas em
  andamento (Zeit, treino e aplicação de redes, downloads, exportações,
  gravações da calculadora) com a barra da mais antiga; um clique abre Tasks.
- **Avisos** no canto: uma tarefa que termina ("LandTrendr terminou em 2 min
  13 s", Mostrar) ou que falha (o erro, Ver o log), somem sozinhos. Com a
  janela em segundo plano, o pedido de atenção do sistema
  (`ViewportCommand::RequestUserAttention`: ícone piscando na barra de
  tarefas, o Dock no macOS), sem dependência nova.

#### Fase 49 — Paleta de comandos
- `Ctrl+K` (também `Ctrl+Shift+P`): uma caixa de busca sobre tudo o que o
  Janus faz: os itens dos menus, as ferramentas do Zeit e das redes, os 275
  índices (mostrados na camada ativa), os modos de exibição, os painéis, as
  camadas abertas (torná-la ativa, aproximar), as configurações.
- Busca aproximada (subsequência, palavras em qualquer ordem, sinônimos curtos:
  "ndvi", "desmat" não; nomes em inglês como a interface), categoria e atalho
  de cada comando, os usados por último primeiro; setas e Enter.
- Os comandos chamam os mesmos métodos do `State` que os menus: nada
  duplicado; os desabilitados aparecem com o porquê.

#### Fase 50 — Painel Layers
- Opacidade por camada e filtro por nome já existem.
- **Modo de mistura** por camada: Normal, Multiply, Screen, Add, Darken,
  Lighten. Na GPU, um pipeline por modo (fatores de mistura fixos; o shader
  devolve a cor já combinada com a opacidade): sem custo por pixel a mais.
- **Grupos**: linha de grupo com olho, dobra e menu; *Group selected*
  (menu da linha e paleta), arrastar uma camada para dentro ou para fora, desagrupar,
  renomear. Os membros ficam contíguos na ordem de desenho e se movem juntos.
- **Copiar e colar estilo** (modo, colormap, faixa, por data, classes) de uma
  camada para as selecionadas; **estilos salvos** com nome (um arquivo nas
  configurações), aplicados pelo menu da camada ou pela paleta.

#### Fase 51 — Navegação
- **Ir para coordenada** (`Ctrl+G`; o `Ctrl+J` já abre o Exports): lat/lon decimal ou em graus, minutos e
  segundos, x y no CRS da camada, UTM (`23S 456789 7654321`), `EPSG:n x y`;
  uma marca temporária no ponto e, se quiser, um pino.
- **Vistas favoritas**: a área (centro em lon/lat e largura em metros, de
  qualquer CRS), a data e as camadas visíveis, com nome; menu View e paleta.
- **Minimapa** num canto do mapa: a camada ativa inteira, o retângulo da vista;
  clicar ou arrastar nele move o mapa. Desenhado num alvo pequeno da GPU só
  quando o que mostra muda.
- **Lupa**: a cortina (`C`) ganha a forma de um círculo que segue o cursor
  (raio ajustável com a roda + Alt), a outra camada dentro dele.

#### Fase 52 — Proveniência
- Cada resultado (mapa de uma ferramenta do Zeit, das redes, da calculadora,
  série que uma rodada escreveu) guarda de onde veio: ferramenta, versões do
  Janus e do Zeit, quando, quanto tempo, a série de entrada (arquivos, banda ou
  expressão, máscara de qualidade), a janela e o escopo, os parâmetros (os
  diferentes do padrão destacados), os arquivos de saída. Gravado num
  `provenance.json` ao lado do `job.json`.
- No menu do resultado: *Provenance...* (janela), *Run again with these
  parameters...* (a janela da ferramenta com eles e o mesmo escopo), *Copy
  Python* (o script que refaz a rodada inteira com o Zeit e grava os mesmos
  mapas), *Open folder*.

#### Fase 53 — Prévia num recorte
- Na janela de uma ferramenta, *Preview*: roda num recorte pequeno (a ROI, ou
  até 256 × 256 px no centro da vista) numa pasta temporária; o resultado
  aparece como camada marcada *preview* (contorno tracejado da janela no mapa)
  e é trocado pela próxima prévia. *Auto-preview*: de novo quando um parâmetro
  muda, se a estimativa da prévia for de poucos segundos. Depois, *Run* na
  cena inteira como hoje.

#### Fase 54 — Projeto
- File → New / Open project... / Save project (`Ctrl+S`) / Save project as...
  / Recent projects. O `Ctrl+S` passa a salvar o projeto, como em todo
  programa (salvava o resultado de cima como GeoTIFF: fica no menu dele;
  `Ctrl+Shift+S` continua salvando todas as saídas). Um arquivo `.janus` (JSON com versão): caminhos relativos
  ao projeto quando possível (o absoluto como reserva); as séries na ordem
  (entradas, seleção de banda ou expressão, nome, visível, opacidade, mistura,
  grupo, data, modo, colormaps, faixas manuais, estação, RGB, classes), as
  camadas vetoriais, os grupos, os resultados (e a proveniência), pinos, ROI
  e transecto em coordenadas do mapa, a vista, os painéis de mapa e a
  cortina/lupa, o basemap, as vistas favoritas, a camada ativa.
- Abrir: as camadas uma a uma pelo caminho de abertura de sempre, o estado de
  cada uma aplicado quando ela abre; o resto depois da última. Um arquivo que
  sumiu vira um aviso, não um erro que para tudo.
- *Reopen the last session at start* (Settings, desligado por padrão desde a 1.6.2: o usuário liga se quiser): a sessão
  gravada ao sair (e a cada minuto) e reaberta quando o Janus abre sem
  arquivos na linha de comando. O nome do projeto e um `*` (mudado e não
  salvo) no título da janela.

#### Fase 55 — Desfazer global
- `Ctrl+Z` / `Ctrl+Shift+Z` (`Ctrl+Y`) e um menu Edit com *Undo <o quê>*:
  fechar camadas (série, vetorial, resultado: reabertas no mesmo lugar, com o
  estilo, pela restauração da fase 54), estilo e opacidade, mistura, ordem,
  grupos, visibilidade, pinos, ROI, transecto.
- Passos por comparação do estado leve (o do projeto, sem pixels) quadro a
  quadro, agrupados enquanto um controle é arrastado; o fechar de camadas
  guarda a entrada da camada antes de fechá-la. O desfazer de vértices
  enquanto se desenha a ROI ou o transecto continua local.

### FORCE: a janela Time series analysis (fase 56, pedida em 2026-11-07)

O valor do FORCE está na cadeia, não em cada peça: ninguém quer o *Fold by period* sozinho, e
sim ir da série a um cubo de features ou a um mapa. As 8 ferramentas do TSA (1.16.0) estão
espalhadas por *Data preparation*, *Temporal dynamics* e *Change detection*, e quem não conhece o
FORCE não sabe a ordem. A proposta completa está no `IDEAS.md` do Zeit (Fase 23, "O FORCE no
Janus: duas janelas"); a de Level 2 (correção atmosférica, coregistro, topografia, NBAR, ajuste
espectral, merge, ImproPhe) vem depois desta (feita: fase 57, 1.19.0).

**A janela é só orquestração.** As ferramentas comuns ficam como estão. Cada etapa chama a
ferramenta que já existe (`janus_zeit::job::run_job`), com os mesmos parâmetros (o
`self.zeit.params(tool)` que a janela da ferramenta edita: mudar um lado muda o outro). Nada de
cálculo novo. A proveniência registra cada etapa e o *Copy Python* dá a cadeia inteira.

**A cadeia** (a do FORCE TSA):

```
série (+ banda de qualidade)
 ├─ Clear-sky observations (na série bruta, com a máscara)
 └─ Interpolate (opcional) → Standardize (opcional) = a série de análise
     ├─ Temporal metrics (STM)          → mapas
     ├─ Fold by period (métricas, por)  → séries
     ├─ Linear trend of a fold           → mapas
     ├─ CAT                              → mapas
     └─ Polar phenology (só série regular: pede o Interpolate) → séries
```

O Linear trend e o CAT dobram a série eles mesmos (`metric`, `by`), então não leem a saída do
Fold. A série interpolada já usou a máscara: as etapas depois dela não têm banda de qualidade.

**Como roda:** uma tarefa só (um `Job` em `self.zeit.jobs`, com o progresso somado e o cancelar
de sempre), numa pasta `results/{série}_tsa_{hora}/` com uma subpasta por etapa
(`01_interpolate/` ...), cada uma com o seu `job.json`, `job.log`, `provenance.json` e
`rerun.py`. A série de análise passa de uma etapa à outra por arquivo: o GeoTIFF da etapa é aberto
com `janus_cube::open_cube` e vira VRTs (`base_spec` + `series_inputs`) para a próxima. As saídas
de todas as etapas voltam como camadas pelo `pump_zeit_jobs`.

**A janela** (o padrão da Classification, `ml.rs`): `panels::fitted_window`, três abas por
`selectable_value`, o estado num `TsaUi` no `App`, Tools → *Time series analysis (FORCE)...*, a
paleta e `--window tsa`.

```
Time series analysis
[ Input ]  [ Steps ]  [ Output ]
 Série: S2 2018-2024 · banda: NDVI · máscara de qualidade ✓
 ☑ Clear-sky observations      ☑ Interpolate: RBF, 16 dias
 ☐ Standardize
 ☑ Temporal metrics: mediana, p10, p90, desvio
 ☑ Fold: por ano → média   ☐ Linear trend  ☐ CAT  ☐ Polar phenology
 Gráfico no cursor: obs. brutas · limpas · interpolada · fold
 To look at: 2019 tem 6 obs. · a última temporada é cortada · série irregular
 Output: escopo (inteira, visível, ROI) · [Run] · [Use in Classification]
```

- *Steps*: cada etapa com o seu formulário (o `params_form` da ferramenta), recolhido quando
  desligada.
- *To look at* (o bloco da Classification, `Warning { level, text }`), tirado das datas e dos
  parâmetros: anos com poucas datas, a série irregular com a Fenologia polar ligada sem o
  Interpolate, o passo do Interpolate menor que o intervalo típico entre datas, a última
  temporada cortada, a série sem banda de qualidade com o CSO ligado.
- O gráfico do pixel sob o cursor com a série bruta, as datas limpas e as sobreposições de cada
  etapa ligada (`run_pixel`).
- *Use in Classification*: abre a série escolhida das saídas (a interpolada ou um Fold) como a
  série ativa e abre a Classification nela.

**Etapas:**

| Etapa | Conteúdo |
|---|---|
| 56a | O `TsaUi`, a janela com as três abas, os formulários das etapas e a cadeia numa tarefa (por arquivo, uma subpasta e uma proveniência por etapa); um teste da cadeia contra as ferramentas rodadas uma a uma (os mesmos valores) |
| 56b | O *To look at* e o gráfico do pixel sob o cursor |
| 56c | O *Copy Python* da cadeia (as chamadas de `janus_zeit::python::calls` em sequência, os nomes das variáveis encadeados, conferido no Zeit) e o *Use in Classification* |
| 56d | O `--selftest-ui`, as capturas (`--shots tsa`), a página no site e a documentação: feito (o autoteste e a documentação em 2026-11-07; as capturas e a página `site/tsa.html` 1.37.0, 2026-12-29) |

- **Feito (2026-11-07):** `crates/janus-app/src/tsa.rs`, tudo numa janela só (338b683, b3a2040,
  931a443, d06b8e8). 56a: o `TsaUi`, as três abas, os formulários das etapas (os mesmos
  parâmetros das janelas das ferramentas) e a cadeia numa tarefa, uma subpasta por etapa e a
  série de análise passada por arquivo; um teste compara a cadeia com as ferramentas rodadas uma
  a uma. 56b: o *To look at* (`advice()`, só das datas e dos parâmetros: anos com poucas datas,
  primeiro ou último ano cortado, grade do Interpolate fora de escala, banda de qualidade
  ausente, tendência sobre menos de 5 anos) e o gráfico do pixel. 56c: o *Copy Python* da cadeia
  e o *Use in Classification*, com a proveniência da cadeia na pasta raiz (`provenance.json`,
  `rerun.py`; o *Run again* liga as mesmas etapas na janela). Onde saiu do plano: (1) o gráfico
  do pixel não usa a série interpolada do raster: encadeia o `run_pixel` de cada etapa e as que
  vêm depois do Interpolate leem os valores dele na grade de `janus_zeit::interpolate_days` (as
  datas que a execução em raster grava como bandas), arredondados a f32 como o GeoTIFF; o teste
  o compara com a cadeia em raster em cinco pixels (a série interpolada, a padronizada e o Fold
  bit a bit, o Temporal metrics até os 6 dígitos das suas linhas); (2) *Temporal metrics* e
  *Clear-sky observations* não têm sobreposição no gráfico: só linhas (rows), e o gráfico mostra
  as que têm; (3) o script da cadeia não é um script novo: é composto dos geradores das próprias
  ferramentas (`janus_zeit::python::calls`, o `run_code` do `python.rs` refeito das mesmas peças,
  com a saída igual), as chamadas numeradas (`result1`...) e a série de análise numa variável
  (`analysis`), e foi conferido no Zeit com `JANUS_PYTHON` (16 saídas, 3792 valores, no máximo
  6,9e-7 da cadeia). 56d, o autoteste: `ui_test_tsa.rs`, estágios 300-309 (a janela e as três
  abas, o *To look at* contra o `advice()`, a Fenologia polar recusada nas datas irregulares e
  liberada com o Interpolate ligado, o gráfico do pixel com a série de análise do tamanho da grade
  do Interpolate, a cadeia padrão numa tarefa com a pasta raiz, as subpastas, os mapas e as
  séries, o *Copy Python* e o *Use in Classification*), e a seção "Time series analysis (FORCE)"
  do `docs/usage.md`. As capturas (`--shots tsa`, `shots_tsa.rs`) e a página do site
  (`site/tsa.html`, sobre a série de EVI do oeste da França) ficaram prontas 1.37.0, 2026-12-29.

### FORCE: a janela Analysis-ready data (fase 57, 2026-11-07)

A segunda janela da proposta (`IDEAS.md` do Zeit, Fase 23): da série de reflectância até um cubo
harmonizado, no padrão da janela de Time series analysis (`tsa.rs`): só orquestração, cada etapa
a ferramenta que existe com os parâmetros da janela dela, uma tarefa com uma subpasta por etapa,
a proveniência e o *Copy Python* da cadeia. As ferramentas já estão no Janus: NBAR (26971a8,
bee30a0), Spectral adjustment to Sentinel-2A e Tasseled Cap (271b45c), ImproPhe (c1681e9). As
etapas 23e-23g do Zeit (topografia, coregistro, correção atmosférica) entram na lista quando
existirem.

**A cadeia:**

```
série de reflectância (bandas por papel; ângulos das bandas ou dos MTD_TL.xml do Sentinel-2)
 → NBAR (opcional)
 → Spectral adjustment to Sentinel-2A (opcional; datas do Sentinel-2 passam como estão)
 = a série harmonizada
 → Tasseled Cap (opcional, um produto)
 → ImproPhe (opcional: a série harmonizada é a fina, a grossa outra série aberta)
```

**O que esta janela tem e a de TSA não:** o NBAR e o ajuste espectral escrevem **uma série por
banda**, e a etapa seguinte lê **uma série com várias bandas por data**, os papéis mapeados. Entre
as etapas, as séries por banda viram uma série multibanda (um VRT por data, uma banda de cada
arquivo, a descrição de cada banda o seu papel, para o `guess_band_roles` mapear sozinho), que é
também a saída "série harmonizada" que o usuário abre e usa nas outras ferramentas e na janela de
TSA.

**A janela:** Input (a série, as bandas por papel, de onde vêm os sensores e os ângulos de cada
data: o que `janus_zeit::sensors` e `janus_zeit::granules` acham, com as datas sem eles),
Steps (cada etapa com o seu formulário; *To look at*: datas sem sensor ou sem metadados de
ângulo, bandas não mapeadas, datas do Sentinel-2 no ajuste, a série já NBAR do HLS), Output
(escopo, Run, a prévia na ROI e a cortina de antes e depois entre a série de entrada e a
harmonizada, *Copy Python*, *Use in Time series analysis*). Tools → *Analysis-ready data
(FORCE)...*, a paleta e `--window ard`.

**Etapas:**

| Etapa | Conteúdo |
|---|---|
| 57a | A janela (três abas, os formulários), a cadeia numa tarefa com a série multibanda entre as etapas; o teste da cadeia contra as ferramentas rodadas uma a uma |
| 57b | O *To look at*, a prévia na ROI com a cortina de antes e depois, *Use in Time series analysis* |
| 57c | O *Copy Python* da cadeia (conferido no Zeit), a proveniência da raiz, o autoteste (`--selftest-ui`), a documentação |

- **Feito (2026-11-07):** `crates/janus-app/src/ard.rs` e `chain.rs`, tudo numa janela só
  (8ee4c2b, add44e3 e o commit da 57c). 57a: o `ArdUi`, as três abas, os formulários das
  etapas (os mesmos parâmetros das janelas das ferramentas) e a cadeia numa tarefa, uma subpasta
  por etapa; entre as etapas, as séries por banda do NBAR e do ajuste viram uma série multibanda
  (um VRT por data, uma banda de cada arquivo, a descrição de cada banda o seu papel, a banda de
  qualidade e a regra da série crua, os metadados STAC e o nome de arquivo de cada data, para que
  o sensor e os ângulos de cada data sejam achados como na crua), que é também a saída *Harmonized
  series*; o corredor das duas cadeias (`run_step`, `spawn_job`) foi para o `chain.rs` sem mudar o
  comportamento da janela de TSA; um teste compara a cadeia com as ferramentas rodadas uma a uma
  (os mesmos bits). 57b: o *To look at* (`advice()`), a prévia na ROI com a cortina de antes e
  depois (as peças da prévia das ferramentas: contorno tracejado, pasta removida com a prévia) e o
  *Use in Time series analysis*. 57c: o *Copy Python* da cadeia (`chain_code` do `ard.rs`: o
  `janus_zeit::python::pixel_script`, como o `chain_code` do TSA, com os `Step` que leem a série
  harmonizada: `reads_harmonized` e `harmonizes`) e a proveniência da raiz
  (`kind: "ard"`, as etapas com parâmetros e subpastas, as deixadas de fora e por quê, o
  `rerun.py` igual ao *Copy Python*; o *Run again* liga as mesmas etapas na janela). O autoteste
  `ui_test_ard.rs`, estágios 310-319, na série Landsat do `make_selftest_data.py` (a pasta
  `landsat`, seis bandas e Fmask, sem bandas de ângulo: o NBAR é deixado de fora e a cadeia
  segue com o ajuste e o Tasseled Cap), e as seções do `docs/usage.md` e do `docs/architecture.md`.
  Onde saiu do plano: (1) entre as etapas o script não faz uma série multibanda por arquivo: a
  etapa que escreve bandas deixa um `DataArray` `harmonized` (o resultado do NBAR, ou o do ajuste
  com as dez bandas renomeadas pelos papéis, como o `assemble` as descreve) e as etapas seguintes
  leem as bandas dele; a banda de qualidade e as datas continuam as da série crua (o VRT carrega
  as mesmas), e o ImproPhe toma o `harmonized` como a série fina (as datas recusadas pela banda de
  qualidade ficam ausentes, como em `improphe_cubes`) e a grossa dos arquivos dela; (2) conferido
  no Zeit com `JANUS_PYTHON` na série de 8 datas do teste da cadeia (NBAR, ajuste, Tasseled Cap e
  ImproPhe, 158 bandas, 3428 valores finitos, no máximo 8,4e-7 da cadeia em valor relativo a
  max(|v|, 1000): os valores são refletância x 10000 em float32); (3) a prévia desligada com a
  série colhida ainda sendo aberta (`self.opening`) deixava uma camada órfã: o `ard_preview_stop`
  agora guarda a pasta e `ard_drop_orphans` a remove quando a camada chega; (4) uma ROI some
  quando as séries da cadeia abrem (o ROI pertence à grade da camada ativa, que elas tomam por um
  instante), então o autoteste a desenha de novo antes de cada prévia e do *Run again*.

**2026-11-14:** o pin do zeit-core foi para o Zeit 3.6.0 (b98da66), que traz os módulos do Level 2 (l2scene, s2l1c, fmask, cloud_dist, solpos, atmo, aod, gas, radtran, topo, qai, parallax, resmerge, coreg), as etapas 23e-23g que esta lista esperava.

### Multiplataforma: Windows, Linux e macOS (Apple Silicon)
- Objetivo: o Janus deve rodar nos três. **Nenhum código de sistema operacional
  entra no código comum**: fica isolado (`src/platform.*`, `ZeitProcess`) e
  listado aqui. Dependências novas devem ser multiplataforma.
- Situação (0.11.0): **Windows** e **Linux x86_64** compilados e testados
  (Linux no WSL, Ubuntu 24.04, com os mesmos autotestes); **macOS** (Apple
  Silicon, macOS 26) compilado da fonte com GDAL do conda, autotestes de UI e do
  Zeit passando; faltava o bundle `.app` (**feito**: as releases saem com o `Janus.app`
  num `.dmg`).

| Onde | Windows | Linux | macOS |
|---|---|---|---|
| `src/platform.cpp` | IFileOpenDialog, IOCTL de seek penalty, Explorer | `zenity`/`kdialog`, `/sys/dev/block/*/queue/rotational`, `xdg-open`, `~/.local/share/janus` | AppleScript, `open`, `~/Library/Application Support/Janus`, cache em `~/Library/Caches/Janus` (fora do Time Machine) (diálogos não testados) |
| `ZeitProcess` (`src/zeit_client.cpp`) | CreateProcess + pipes, lista de handles herdados | `posix_spawn` + pipes (testado) | o mesmo (testado) |
| `jn.com` (`src/launcher.cpp`) | truque do `.com` para o console | desnecessário: um binário só | idem |
| runtime do Zeit | Python *embeddable* | `python-build-standalone` *stripped* + wheels manylinux, `strip --strip-debug` (638 MB) | receita `macos_arm64`: wheels até `macosx_15_0`, `strip -S` seguido de `codesign --force --sign -` (o strip invalida a assinatura e o kernel mata o processo) (446 MB) |
| bibliotecas | `deploy_runtime.cmake` (dumpbin) | `package_linux.cmake`: `GET_RUNTIME_DEPENDENCIES`, RPATH `$ORIGIN/lib`; glibc, OpenGL e X11 vêm do sistema | `package_macos.cmake`: `GET_RUNTIME_DEPENDENCIES` para `Contents/Frameworks` (as libs do conda já usam `@rpath` + `@loader_path/`), RPATH `@executable_path/../Frameworks`, dados e runtime em `Contents/Resources` (`platform::resourceDir`) |
| pacote | Inno Setup (122 MB) | `.tar.xz` portátil (172 MB) com `janus.desktop`; AppImage/.deb depois | `Janus.app` em `.dmg` (199 MB), assinatura ad hoc; Developer ID + notarização quando houver conta Apple Developer; "Abrir com" do Finder via `application:openURLs:` acrescentado ao delegate do GLFW |
| CI | GitHub Actions: build, `--selftest-zeit`, instalador instalado em silêncio e testado | build, autotestes de UI (Xvfb + Mesa) e do Zeit, pacote extraído e testado | build, `--selftest-zeit`, app do `.dmg` testado (os runners não têm Metal utilizável para o teste de UI) |
| renderer (`gpu_*`, `render_backend_*`) | OpenGL 3.3 core | OpenGL 3.3 core (WSLg/Mesa) | **Metal** (`gpu_metal.mm`, `render_backend_metal.mm`): o buffer do cubo é o próprio array do `Overview` (alinhado à página, `newBufferWithBytesNoCopy`: nada é enviado, o cubo existe uma vez na RAM e o `--budget` é o total), estatísticas em buffers compartilhados lidos pela CPU sem cópia, MSL compilado na abertura, `CAMetalLayer` na resolução Retina; `-DJANUS_RENDERER=GL` mantém o caminho OpenGL para comparar. Medido (cubo de 1 GB, M4, Release): pico de 1,2 GB com cache (GL: 3,8 GB; Metal com cópia: 2,2 GB), 2,0 GB a frio (GL: 3,8 GB), carga 0,2 s com cache e 0,6 s a frio (GL: 0,4 s e 0,8 s), primeiro quadro ~90 ms contra ~115 ms; pixels idênticos nos 10 modos |
| gestos (`platform::takeGestures`) | roda = zoom | roda = zoom | `platform_mac.mm`: monitor local do `NSEvent`; pinça = zoom, rolagem com fases de gesto (trackpad, Magic Mouse) = mover; roda de mouse = zoom, mesmo com rolagem suave (deltas precisos, ex.: Logitech), que não tem fases |
| densidade da tela | 1 pixel por ponto | idem | Retina: 2 pixels por ponto; o mapa é desenhado em `FramebufferScale` do viewport onde está, e o nível dos tiles é escolhido por pixel de tela |

## Roadmap

| Fase | Versão | Conteúdo | Status |
|---|---|---|---|
| 0 | 0.3.0 | Migração para `tsv`, tudo em inglês, README, IDEIAS.md, abertura medida e otimizada | concluída |
| 1 | 0.4.0 | Runtime Python embutido, ponte do Zeit, menu de ferramentas, tarefas, resultados como camadas, **LandTrendr** (pixel + raster), zoom limitado ao extent | concluída |
| 2 | 0.5.0 | **Espaço de trabalho**: painel **Layers** sempre ativo (todas as camadas, inclusive o raster inicial, ligar/desligar), **várias séries abertas ao mesmo tempo** com o gráfico mostrando todas ou uma, **painéis destacáveis** para outros monitores, **árvore de arquivos** | concluída |
| 3 | 0.6.0 | **Mann-Kendall** (variantes do Zeit) e **BFAST / BFAST Lite / BFAST Monitor** | concluída |
| 4 | 0.7.0 | Cubo com várias bandas por data + máscara de qualidade; **fenologia** e **CCDC** | concluída |
| 5 | 0.8.0 | **Ferramentas mais fáceis de usar**: estimativa de tempo antes de rodar (medida pelo Zeit numa amostra), ajuste do Zeit nas séries de **todas as camadas** | concluída |
| 6 | 0.9.0 | Mais do Zeit: **suavização** (Whittaker/Savitzky-Golay) no gráfico, **TWDTW** (classificação por padrões tirados dos pinos) | concluída |
| 7 | 0.10.0 | **Linux**: compilar e testar (ambiente conda-forge), processos POSIX para o Zeit, runtime com `python-build-standalone`, pacote `.tar.xz` portátil | concluída |
| 8 | 0.11.0 | **Dados categóricos** (detecção, cores e nomes de classe, legenda, gráfico em degraus, estatísticas de classe); Mann-Kendall fora da tabela de estatísticas | concluída |
| 9 | 0.22.0 | **Reprojeção** de camadas com CRS diferente (grade de warp na GPU) e **ROI em todas as camadas** | concluída |
| — | 0.16.0 | **Mapas lado a lado**: painéis de mapa extras (View → New map view), cada um com uma camada e, se quiser, data e modo próprios; todos na mesma área (compartilham `scale_`/`offset_`, cada canvas centrado como o principal), cursor espelhado como cruz, pinos e ROI em todos. Um alvo de desenho por painel (`Gpu::beginMap(..., slot)`); `TileManager::tick()` uma vez por quadro, para que vários painéis pedindo tiles da mesma camada não descartem os pedidos uns dos outros | concluída |
| — | 0.17.0 | **Janus**: o tsv passa a se chamar Janus (comando `jn`; repositório `sacridini/janus`); pastas de dados e cache migradas na primeira abertura, o instalador do Windows remove um tsv instalado | concluída |
| 10 | 0.20.0 | **Novas visualizações**: **cortina (swipe)** entre datas/camadas e **transecto espaço-tempo (Hovmöller)** | concluída |
| 11 | 0.19.0 | **Exportação**: mapa visível como PNG (figuras), vista/camada e resultados do Zeit como GeoTIFF (para o QGIS) | concluída |
| 12 | 0.18.0 | **Mapas de diferença (Δ) e de quebra** (ano e magnitude da maior queda), calculados na GPU | concluída |
| 13 | 0.21.0 | **Cache em resolução total** num SSD (blocos de 64×64 por data, compressão sem perda): série exata e ROI em ~1 ms mesmo com os dados num HD | concluída |
| 15 | 0.23.0 | **Mapa de fundo (basemap)**: imagem de satélite/mapa da web por baixo das séries (Esri World Imagery, Sentinel-2 cloudless, OSM, URL XYZ própria), pelo driver WMS/TMS do GDAL, reprojetado pela grade de warp | concluída |
| 16 | 0.24.0 | **Configurações**: janela própria (File → Settings); **limite de núcleos** para o processamento do Janus e do Zeit (padrão: todos menos 2), **tema da interface** (escuro, claro, clássico, Janus) e as opções que estavam no painel Performance | concluída |
| 14 | 0.27.0 | Mais visualizações (painel **Analysis**): anos sobrepostos por dia do ano e mapa de calor ano × dia do ano, área por classe ao longo do tempo e matriz de transição (categóricos), dispersão entre camadas/datas na ROI; box plot da ROI por data | concluída |
| 17 | 0.29.0 | **Embeddings** (TESSERA, AlphaEarth): PCA → RGB em C++ (SIMD, iteração de subespaço), **PCA local da ROI**, **similaridade a um pino** (mapa e gráfico ano a ano), **mudança entre anos**, perfil latente; **baixar embeddings da área visível** pelo Zeit (como o basemap, sobre qualquer série), com barra de progresso no mapa | concluída |
| — | 0.30.0 | **Exportação conferida e com atalhos**: o popup de opções passa a abrir (nunca era desenhado), embeddings como GeoTIFF em resolução total, todas as saídas de uma rodada do Zeit numa pasta, reset do layout (`Ctrl+Shift+R`); faixa Int8 dos embeddings de todos os anos | concluída |
| 18 | 0.31.0 | Mais do Zeit: **CODED** (degradação florestal) e **NDFI** (desmistura espectral, a série vira camada), **Tmask** (nuvens que a banda de qualidade perdeu), **SOM** (agrupamento de trajetórias, série típica no gráfico) e **concordância** entre mapas de mudança | concluída |
| 19 | 0.32.0 | **Hiperespectral** (EnMAP primeiro; PRISMA, EMIT, ENVI em geral): eixo espectral em nm, espectros do cursor, pinos e ROI, RGB por comprimento de onda, bandas e índices por nm em séries de cenas, similaridade espectral e PCA (ver "Hiperespectral" em Decisões) | concluída |
| 20 | 0.33.0 | **ROI poligonal**: `R` e cliques ou laço à mão livre; um polígono de uma camada vetorial (Alt + clique); estatísticas, box plot, PCA local e dispersão nos pixels dentro | concluída |
| 21 | 0.33.0 | **Camadas vetoriais** (OGR: GeoJSON, Shapefile, GeoPackage, KML, CSV de pontos) sobre o mapa em qualquer CRS, **extração de séries** de todos os pontos/polígonos para CSV e **interpretação** estilo TimeSync (`N`/`Shift+N`, rótulos `1`–`9`, data da mudança, notas, exportação) | concluída |
| 22 | 0.33.0 | **Animação**: timelapse de um intervalo de datas em GIF (codificador próprio), MP4 e WebM (ffmpeg externo), com carimbo da data, legenda, barra de escala e basemap | concluída |
| 23 | 0.34.0 | **Composição RGB de três bandas** por data (várias bandas por arquivo: cor verdadeira, falsa-cor infravermelho...), com o gráfico e o cursor no índice ou banda da série | concluída |
| 24 | 0.34.0 | Mais do Zeit: **modelo ajustado do BFAST** (e do Lite e do Monitor) no gráfico, **imagem sintética do CCDC** numa data, **Copy Python** (o código da série, das estatísticas e das chamadas do Zeit) | concluída |
| — | 0.35.0 | **Tema Matrix** (verde fosforescente sobre preto) e **transparência**: o fundo dos painéis translúcido (a área de trabalho aparece por trás; texto e dados opacos) e a opacidade da janela inteira | concluída |
| — | 0.35.1 | A mesma transparência em todos os painéis (os fundos não se somam mais; painéis destacados transparentes no OpenGL) | concluída |
| 25 | 0.36.0 | **COGs remotos**: File → Open URL (`Ctrl+U`) e `jn https://...` (também `s3://`, `gs://`, `az://`), lidos no lugar pelo `/vsicurl/` do GDAL; séries de URLs | concluída |
| 26 | 0.36.0 | **NetCDF / Zarr / HDF**: escolha da variável, tempo CF (calendários de modelos), níveis, variável e nível trocados no painel Display | concluída |
| 27 | 0.36.0 | **Estação (dia do ano)** nas estatísticas, na reprodução e no gráfico, e **composição temporal na GPU** (mediana, média, máx., mín., contagem; ano da data, ±dias, série toda) | concluída |
| 28 | 0.36.0 | **Transecto em polilinha** (distância acumulada, vértices no painel) e **ao longo de uma linha vetorial** (Alt + clique) | concluída |
| 29 | 0.37.0 | **Desenho amostral** (Olofsson et al. 2014): estratos de qualquer camada (classes, intervalos, eventos, combinação de mapas), estrato de borda, limite pela ROI ou por polígonos, tamanho da amostra (eq. 13) e alocação (proporcional, igual, Neyman, manual, mínimo por estrato) com a prévia dos erros esperados, sorteio reprodutível, **projeto em GeoPackage**, interpretação em modo cego | concluída |
| 30 | 0.37.0 | **Acurácia ao vivo**: matriz de erro (pontos e proporção de área), acurácias global, do usuário e do produtor e **área ajustada ± IC** (Stehman 2014), tradução rótulo → classe do mapa, células da matriz que levam aos pontos, convergência do IC, pontos que faltam por estrato, *Copy Python* (`zeit.accuracy`), relatório (HTML + CSV) | concluída |
| 31 | 0.37.0 | **Interpretação avançada**: galeria de recortes por data em volta do ponto, o quadrado do pixel, vários eventos por ponto, confiança, "não sei dizer", leitura antecipada dos próximos pontos, **vários intérpretes** (concordância, kappa, adjudicação, rótulos juntados de outra cópia) | concluída |
| 32 | 0.37.0 | **Comparação de mapas** com a mesma amostra (LandTrendr × CCDC × BFAST × MapBiomas...), **área de mudança por ano ± IC**, acurácia das datas (± k anos, histograma das diferenças) | concluída |
| 33 | — | **SNIC**: superpixels das trajetórias inteiras (`zeit-core`), grades de sementes do R `snic`, rótulos, médias e polígonos (ver "IA" em Decisões) | concluída (sem versão) |
| 34 | — | **Infraestrutura de IA** (`janus-ml`, Burn sobre `wgpu`): amostras de treino de rótulos, projetos de validação, pinos e vetores; treino em tarefa com curvas e matriz de confusão; modelo em arquivo; aplicação em blocos na GPU (classes, probabilidade, entropia) | concluída (sem versão) |
| 35 | — | **TempCNN** (Pelletier et al. 2019), conferido contra o `sits_tempcnn` | concluída (sem versão) |
| 36 | — | **L-TAE** (Garnot & Landrieu 2020), datas irregulares pelo dia do ano, conferido contra o `sits_lighttae` | concluída (sem versão) |
| 37 | — | **Presto** (Tseng et al. 2023), pré-treinado: embeddings no painel Embeddings e ajuste fino com poucas amostras | concluída (sem versão) |
| 38 | — | **U-TAE** (Garnot & Landrieu 2021): segmentação espaço-temporal de recortes, janelas deslizantes, pesos do PASTIS para ajuste fino | concluída (sem versão) |
| 39 | — | **Calculadora de bandas e biblioteca de índices**: os 275 índices do Awesome Spectral Indices por papel da banda e expressões livres no leitor (painel Display, série inteira, Copy Python); Tools → Raster calculator com as camadas abertas por nomes curtos (série × imagem, séries casadas por data, outras grades e CRSs), regras `cond = valor`, editor que colore, completa e aponta erros, `Ctrl+Enter`, resultado em VRT ou COG | concluída (sem versão) |
| 39b | — | **Calculadora temporal** (reduções, grupos de calendário, janelas em dias, defasagens, anomalias, eventos; tipos série/imagem/data; ao vivo e progressiva, a série da expressão no gráfico) | concluída (sem versão): reduções, `argmax`/`argmin`, recortes de calendário (`ndvi[2019-06 .. 2019-09]`, `ndvi[11 .. 2]`), `by year`/`by month`, janelas em dias (`mean(ndvi, 90d)`), defasagens (`ndvi[-1]`, `lag(ndvi, 1y)`), `anomaly(..., base=, by=month/doy)`, eventos (`first`, `last`, `longest`, `persist`); **Live** (o resultado no mapa ao digitar, a redução progressiva "max so far") e **Chart** (a série no cursor, o que as reduções reduzem, o trecho selecionado); reduções lidas por várias datas calculadas uma vez ao gravar GeoTIFFs; comparado ao xarray/pandas |
| 40 | — | **Regularização e preenchimento de lacunas** (passo fixo, mediana/medoide, linear/Whittaker), uma pasta de COGs regulares | concluída (sem versão): Tools → Regularize series (8/16 dias, mensal, anual, N dias; mediana, medoide, data mais limpa; linear ou Whittaker até uma lacuna máxima; camada inteira ou ROI); `janus_zeit::regularize`; contra o Zeit: mediana, medoide, linear e Whittaker iguais (diferença ≤ 3e-8), 4–15× mais rápido com os COGs gravados; contra o `sits_regularize`: 89× (sits 64 s, Janus 0,7 s; o sits sem banda de nuvem dá o primeiro valor do período) |
| 41 | — | **Poligonizar** mapas de mudança e de classes (área em ha, data, magnitude, área mínima) em GeoPackage | concluída (sem versão): *Polygonize...* no menu de um mapa ou série (a data mostrada); 4/8 vizinhos, área mínima (o sieve do Zeit), simplificação; valor, classe, data, área (ha) e perímetro geodésicos, pixels, média de outro mapa; `janus_zeit::polygonize`; os mesmos polígonos do `gdal_polygonize` (todos, em 3 mapas), 1,0–1,5× o tempo dele (que só grava os polígonos) e 1,6–2,2× mais rápido que `rasterio.features.shapes` + áreas do pyproj |
| 42 | — | **Área de mudança e de classes por data** (área do pixel correta, barras, CSV) | concluída (sem versão): Analysis → Areas (e *Area by value...* no menu de um mapa; *Areas...* em Classes); resolução total numa tarefa, camada ou ROI; ha, km², %; CSV; área de cada pixel: constante em projeção de área igual, geodésica nas demais; `janus_zeit::areas`; contra o `terra::expanse`: 2e-9 (lon/lat), 7e-6 (UTM), 3–480× mais rápido |
| 43 | — | **Reprojetar, reamostrar, recortar, alinhar à grade** de outra camada (`GDALWarp`, série data a data ou virtual) | concluída (sem versão): Tools → Reproject, resample, clip (um CRS, o CRS ou a grade de outra camada; tamanho do pixel, -tap; 8 reamostragens, mode para classes; camada, área visível, ROI ou polígonos de uma camada vetorial; nodata, tipo; COG, GeoTIFF ou virtual); `janus_zeit::warp`; bit a bit igual ao `gdalwarp` nos 4 casos, no mesmo tempo; 1,9–2,4× mais rápido que o `rioxarray.reproject` |
| 44 | — | **Rasterizar vetores** na grade da série (atributo, índice, máscara) | concluída (sem versão): Rasterize on the series' grid no menu da camada vetorial (1/0, número do elemento, atributo; texto como classes com nomes e cores; centro ou *all touched*); a camada serve de máscara das ferramentas do Zeit (*Only where X is not 0*); `janus_zeit::rasterize`; igual pixel a pixel ao `gdal_rasterize` e ao rasterio; 1,1× (máscara Byte) a 33× mais rápido que o `gdal_rasterize` no mesmo tipo, 4–6× que o rasterio |
| 45 | — | **Estatística zonal no tempo** (série por polígono, área por classe e por ano de mudança) | concluída (sem versão): Zonal statistics over time no menu da camada vetorial (valores: n, média, desvio, mínimo, p10–p90, máximo; classes: área por data e transições; mapas de datas: área por ano); CSV longo e largo, GeoPackage com as colunas, aba Analysis > Zonal; `janus_zeit::zonal`; igual ao `rasterstats` (35× mais rápido) e 11× mais rápido que o `exactextractr` |
| 46 | — | **Montar uma série** de arquivos soltos e **salvar a série** (COG multibanda, NetCDF/Zarr) | concluída (sem versão): File → Build series (data do nome, bandas e tiles pela chave, VRTs ou COGs) e Save series as (COG multibanda, NetCDF CF, Zarr; camada, visível ou ROI); `janus_zeit::series_io`; VRTs 5× mais rápido que o `gdalbuildvrt`, COGs 2,5× que o `gdal_translate`, valores iguais; NetCDF 1,7× e Zarr 2,1× mais rápido que o `xarray`, que os lê com os mesmos valores e datas |
| 47 | — | **Sentinel-1** pelo STAC (RTC do Planetary Computer, órbita, dB, speckle) | concluída (sem versão): Sentinel-1 RTC (VV, VH) na janela do STAC, a passagem de mais cenas escolhida (direção e órbita relativa), aberta em dB (VVdB; VHdB, VHVVdB e os índices de radar no Display); Tools → Speckle filter (Quegan multitemporal, Lee); `janus_zeit::speckle`; dB igual ao `stackstac` e ao `rasterio` pixel a pixel; filtros iguais ao `scipy` a 2e-7, mais rápidos; guia com o desmatamento de 2024 no quadrado de Rondônia |
| 48 | — | **Barra de status e avisos** (coordenadas, valor, CRS, escala, tarefas; aviso ao terminar, atenção do sistema) | concluída (sem versão) |
| 49 | — | **Paleta de comandos** (`Ctrl+K`: menus, ferramentas, índices, camadas, painéis) | concluída (sem versão) |
| 50 | — | **Painel Layers**: modos de mistura, grupos, copiar/colar estilo, estilos salvos | concluída (sem versão) |
| 51 | — | **Navegação**: ir para coordenada, vistas favoritas, minimapa, lupa | concluída (sem versão) |
| 52 | — | **Proveniência** de cada resultado (parâmetros, versões, entradas; rodar de novo; Copy Python da rodada) | concluída (sem versão) |
| 53 | — | **Prévia** de uma ferramenta na ROI ou num recorte, antes da cena inteira | concluída (sem versão) |
| 54 | — | **Projeto** (`.janus`): salvar, abrir, recentes, reabrir a última sessão | concluída (sem versão) |
| 55 | — | **Desfazer global** (`Ctrl+Z`: fechar camadas, estilo, ordem, pinos, ROI) | concluída (sem versão) |
| 56 | — | **Janela Time series analysis (FORCE TSA)**: a cadeia das 8 ferramentas do TSA numa janela (Input, Steps, Output), *To look at*, gráfico do pixel, *Copy Python* da cadeia, *Use in Classification* | concluída (sem versão; capturas e página do site: 1.37.0, 2026-12-29) |
| 57 | 1.19.0 | **Janela Analysis-ready data (FORCE Level 2)**: NBAR, ajuste espectral, Tasseled Cap e ImproPhe numa cadeia, a série multibanda entre as etapas, prévia na ROI com a cortina de antes e depois | concluída |
| 58 | 1.20.0 | **Relatório de falha**: gancho de panic e minidump das falhas nativas, aviso na abertura seguinte, restaurar a sessão, issue preenchida (nada enviado sozinho) | concluída |
| 59 | 1.20.0 | **A porta de entrada**: boas-vindas, dados de exemplo dos guias, "?" de cada janela para a página do método, referências no hover dos parâmetros | concluída |
| 60 | 1.20.0 | **Figuras**: PNG e SVG do gráfico, do Analysis e do transecto (mm, dpi, tema claro); grade de coordenadas, seta do norte e título no PNG do mapa | concluída |
| 61 | 1.20.0 | **A série ao lado do clima**: eixo Y da direita, deslocar pela defasagem do `corr`; CHIRPS (ERA5 do Planetary Computer acaba em 2020-12: fora) para a área do mapa | concluída |
| 62 | 1.20.0 | **Calibrar os parâmetros nas amostras**: busca por hipercubo latino nos pontos rotulados, omissão × comissão e datas, frente de Pareto, parâmetros que importam, pontos de calibração separados dos da acurácia | concluída |
| 63 | 1.21.0 | **EOF temporal e correlação com defasagem**: os modos das anomalias como mapas, componentes, North, varimax; o r de cada pixel com uma série motora (chuva do CHIRPS), a melhor defasagem, o p com o n efetivo e o FDR; a aba Analysis → Modes | concluída |
| 64 | — | **Cubo 3D, protótipo**: bloco opaco lido da textura que já está na GPU, câmera, eixos, as vistas Valores e Falhas; aprovado pelo usuário | concluída |
| 65 | — | **Cubo, seleção**: plano de corte ligado à data ou banda, histograma e filtro de valores, destaque no mapa | concluída |
| 66 | — | **Cubo, vistas rápidas**: Anomalia (mesma época do ano ou média do pixel), Mudança (um ano antes ou data anterior) e o perfil da cena no tempo | concluída |
| 67 | — | **Cubo, lugar**: recorte, ROI, pinos, Cortina; resolução total em área pequena | em andamento |
| 68 | — | **Cubo, adaptação**: placas, bandas de uma data, classes e radar | planejada |
| 69 | — | **Cubo, vistas de tempo e resumo da série**: Primeira vez, Anos lado a lado | planejada |
| 70 | — | **Cubo, Terreno**: a imagem da data sobre o modelo de elevação | planejada |
| 71 | — | **Cubo, acabamento**: animação girando, PNG, janela separada, guia e autoteste | planejada |

Ordem decidida em 2026-10-08: as fases 10–13 em paralelo (um sub-agente por
fase, cada um num worktree; o merge, os testes e a versão são feitos fase a
fase), depois a 9, que mexe em quase tudo. A versão é atribuída quando a fase
termina.

## Ideias (backlog)

### O que está em aberto (2026-12-29)

As principais pendências, conferidas no código nesta data. Sobras menores de cada versão ficam no histórico dela.

Feito nesta data: colar WKT ou GeoJSON (`Ctrl+V` sobre o mapa ou Edit → Paste geometry...; commit 52b04e5,
1.37.0).

**Análise**
- BFAST Monitor com história estável (hoje usa a história inteira). → Análise
- Nuvem sem banda de qualidade: o `level2` cobre o Sentinel-2 L1C (Fmask); faltam as outras imagens e uma rede
  (s2cloudless, CloudSEN12). → ENVI, item 7
- STARFM e ESTARFM (o ImproPhe cobre parte). → ENVI, item 6
- Agrupamento espacial local (LISA, Moran) e um atalho para os índices em Spectral analysis. → Menu Tools
- AOA do Presto e ajuste fino do codificador inteiro. → Área de aplicabilidade; fase 37
- Validação: desenho sistemático, aleatório simples e em dois estágios; bloco 3 × 3; segmentos com rótulo;
  área por classe e ano; acurácia por confiança; vários intérpretes ao mesmo tempo num arquivo de rede.
  → Depois das fases 29–32
- Hiperespectral: máscaras de qualidade do EnMAP, zigue-zague VNIR/SWIR, PRISMA e EMIT com cena real.
  → Dados e desempenho
- Pequenos: `desawtooth` na suavização; máscara de qualidade do MODIS; Tasseled Cap no Display e na
  calculadora. → Mais do Zeit; ENVI, item 3
- ImproPhe um bloco (tile) a tempo e `view_band="each"` no NBAR. → histórico, 1.17.0

**Visualizador**
- Travadinha do mapa depois de separar e devolver o painel (relato de 2026-11-23, sem causa).
- Barra de escala e seta do norte na tela (hoje só no PNG e na animação).
- Piscar entre camadas (hoje o `Space` liga e desliga à mão).
- Relevo sombreado (o terreno tinha ficado de fora no plano das fases 39–47).
- Busca por nome de lugar (pede um serviço externo).
- Animação com os painéis de mapa lado a lado e a série do pino no canto. → Depois das fases 20–22
- Composição temporal como GeoTIFF e em resolução total ao aproximar; longitudes 0–360 centradas em 0.
  → Dados e desempenho
- Camadas web: zoom para a extensão de um mapa, TIME do WMTS pela data da série, auditoria de layout do
  diálogo. → Vetores (2026-11-04)

**Interface**
- *Visible area* nos mapas das execuções; a seleção de feições no projeto e no desfazer; o range digitado preso
  ao mínimo e ao máximo do raster; as janelas de ferramentas com o mapa no CRS de um vetor.
  → histórico, 1.24.0–1.28.0
- Interpretação: avisar quando o `Shift+E` não vale (modo por ano) e quando o teclado é da interpretação.
  → Atalhos de teclado
- Dados de exemplo da fenologia e da validação, com o estilo do guia (um `.janus`). → fase 59

**Plataformas**
- As janelas novas (1.35.1, 1.36.0) num Mac de verdade, e arrastar as bordas delas à mão. → histórico, 1.36.0
- Relatório de falha com minidump no Linux e no macOS (hoje só o marcador de saída suja). → fase 58

**A conferir**
- Mosaico do Sentinel-1 do CDSE: precisa de chaves S3; ver se é linear ou dB. → histórico, 1.36.0
- `ZEIT_DEFAULTS` diz 365.25 para o `period` do `interpolate`, e o Zeit diz None. → histórico, 1.36.0
- Licença do EWMACD, não encontrada (perguntar ao autor). As outras foram conferidas em 2026-11-16: LandTrendr com
  permissão, CODED MIT, twdtw e snic.c compatíveis com a GPL-3. → histórico, 1.15.0
- `granule_metadata` do Earth Search lido na rede; NetCDF remoto com várias variáveis; CHIRPS contra o
  rasterio. → histórico, 1.17.0; Dados e desempenho; fase 61
- Composições prontas por sensor: já há predefinições pelo papel ou comprimento de onda das bandas (0.34.0);
  ver se ainda falta alguma.

### Análise
- ~~Mapa de **quebra**: ano e magnitude da maior queda por pixel (barato na GPU)~~ — feito na 0.18.0
  (fase 12).
- ~~Mapa de **tendência significativa**~~ — feito na 0.6.0 (Mann-Kendall do Zeit,
  mapa "Significant Sen's slope").
- ~~**Estimativa de tempo**~~ — feita na 0.8.0 (ver histórico). Ideia original: estimar antes de rodar uma ferramenta lenta (BFAST ~2–3 ms/pixel:
  uma cena Landsat inteira levaria horas). Ideia: o manifesto declara um custo por
  pixel medido e a janela mostra a estimativa para o escopo escolhido.
- ~~BFAST: desenhar o **modelo ajustado** (tendência + sazonalidade) no gráfico~~
  — feito na 0.34.0 (ajustado de novo na ponte entre as quebras do Zeit).
- BFAST Monitor: história estável (o R corta a parte instável da história; o
  Zeit usa a história inteira, o que gera alarmes falsos após uma quebra antiga).
- ~~Mapa de **diferença** entre duas datas (Δ)~~ — feito na 0.18.0 (fase 12).
- ~~**Boxplot por data** da ROI~~ — feito na 0.27.0. ~~Histograma dos valores da série~~ — há o do painel
  Display e a densidade da ROI no gráfico.
- ~~**Suavização** opcional da série (média móvel, Savitzky-Golay)~~ — feita na 0.9.0 (Whittaker e
  Savitzky-Golay).
- ~~Para séries intra-anuais: **um ano sobre o outro** (eixo = dia do ano),
  climatologia (média ± desvio por mês)~~ — feito na 0.27.0 (Analysis →
  Seasonal).

### Dados e desempenho
- **Hiperespectral, depois da fase 19**: as máscaras de qualidade do EnMAP
  (`QL_QUALITY_CLOUD`, `…_CLOUDSHADOW`, `…_HAZE`: arquivos à parte, não uma
  banda do mesmo arquivo como o Fmask) numa série de cenas; o zigue-zague da
  sobreposição VNIR/SWIR (≈ 950–995 nm) no gráfico; outros produtos (PRISMA
  em HDF5, EMIT em NetCDF) testados com uma cena real.
- **Cache em resolução total**, em blocos com o tempo contíguo (estilo Zarr) num
  SSD: série exata e ROI em ~1 ms mesmo com os dados num HD → **feito na 0.21.0**
  (fase 13).
- Ferramenta "**otimizar dados**": converter para COG com overviews internos.
  Medido em 2026-10-08: ~2,5× mais rápido com os arquivos na RAM (ver
  "Leitura em HD mecânico"); deixado de lado por ora. Se voltar: escolher o
  tamanho do overview alinhado aos níveis do COG.
- ~~**Exportação** (hoje só "Copy CSV"): mapa visível em PNG, vista e resultados
  em GeoTIFF~~ — feita na 0.19.0 (fase 11).
- **Mapa de fundo** (pedido em 2026-10-08) → fase 15, **feito na 0.23.0**. Sem dependência nova: o
  GDAL embutido tem o driver WMS/TMS e a `libcurl` já vai no instalador.
  Testado: recorte de ~22×22 km da Esri World Imagery em 1024×1024 px em ~2,3 s
  da internet e ~1,2 s do cache em disco do GDAL. Os tiles estão em EPSG:3857 e
  passam pela grade de warp da 0.22.0. Desligado por padrão; atribuição no
  mapa e no PNG exportado. Google Satellite só por URL própria com chave
  (os termos proíbem usar os tiles direto).
- ~~NetCDF com dimensão de tempo~~ — feito na 0.36.0 (fase 26); ~~reprojeção~~ —
  0.22.0; ~~paletas por classe~~ — 0.11.0.
- Depois das fases 25–28: STAC (buscar as cenas de uma área e montar a série
  de URLs sozinho); Planetary Computer sem colar URLs assinadas (pede o token
  da API); longitudes 0–360 dos arquivos de clima centradas em 0 para o
  basemap; o seletor de variáveis para NetCDF remoto; a composição como camada
  (GeoTIFF em resolução total) e em resolução total ao aproximar.
  - **Feito depois:** a janela do STAC (fases do STAC e 47), com o token do
    Planetary Computer pedido e renovado pelo Janus. O seletor de variáveis abre
    URLs pelo mesmo caminho do GDAL (não conferido com um NetCDF remoto). A
    calculadora e a composição do STAC gravam reduções no tempo em GeoTIFF; a
    composição do painel Display e as longitudes 0–360 seguem em aberto.

### Interface
- **Visualizações sugeridas** (2026-10-08, ordem de prioridade): transecto
  espaço-tempo (linha no mapa → imagem distância × data); mapa de calor ano ×
  dia do ano/mês da série; cortina (swipe) entre duas datas ou camadas;
  dispersão entre camadas/datas na ROI; para categóricos, área por classe ao
  longo do tempo e matriz de transição entre duas datas. → cortina e
  transecto na fase 10; o resto na fase 14. **Feitas** (0.20.0 e 0.27.0).
- ~~Painel Layers, várias séries ao mesmo tempo, painéis destacáveis, árvore de
  arquivos~~ — feitos na 0.5.0 (detalhes no histórico).
- ~~Camadas com **CRS diferentes**~~ — feito na 0.22.0 (grade de warp na GPU).
- ~~**ROI em todas as camadas**~~ — feito na 0.22.0. ~~Zeit nas outras camadas~~ —
  feito na 0.8.0 (ferramentas de uma banda; as multibanda só na ativa).
- ~~Árvore de arquivos: mostrar as datas reconhecidas e quantos arquivos formam a
  série antes de abrir; favoritos~~ — feito na 0.27.0.
- ~~Arrastar e soltar com Shift para **adicionar** como camada~~ — feito na 0.27.0.
- **Ordem das abas laterais**: Layers/Files primeiro, depois Display; o painel
  **Performance desligado por padrão**, ligado por View → Performance para quem
  quiser (pedido em 2026-10-08; feito na 0.7.0).
- ~~Zoom out limitado ao extent~~ — feito na 0.4.0.

### Mais do Zeit (levantamento de 2026-10-10)
- Feitos na 0.31.0: CODED + NDFI, Tmask, SOM, concordância.
- ~~**Classificação a partir de pinos** (`zeit.classify`, Random Forest; ótima nos
  embeddings): pede o scikit-learn no runtime, evitado de propósito na fase 17.
  O modo "ajustar e aplicar" da ponte (o do SOM) já serve.~~ — feita na 1.7.0, em
  Rust, sem scikit-learn (ver "Random Forest e pinos por classe").
- ~~**Imagem sintética do CCDC**~~ — feita na 0.34.0 (ferramenta própria: roda o
  CCDC e avalia os modelos na data; não guarda os coeficientes entre rodadas).
- Ganhos pequenos: `desawtooth` como opção da suavização, filtros de maioria e
  de área mínima (`apply_majority_filter`, `apply_mmu_filter`) nos mapas de
  classe, as regras de qualidade do Zeit (`qc_sentinel2_scl`, `qc_modis_*`).
  **Em parte**: os filtros de maioria e de área mínima e o `desawtooth` das
  classes vieram na 1.2.0 (Post-processing), e a regra do SCL na máscara de QA
  (1.31.0); faltam o `desawtooth` na suavização e as regras do MODIS.
- ~~**SNIC** no cubo (segmentos de trajetórias parecidas): puxa para SIG; depois.~~
  — feito na fase 33 (sem versão).
- Decisões grandes: **séries por STAC** (compostos anuais da área visível, como
  os embeddings; dependências pesadas e downloads longos) e **interpretação
  visual + acurácia** (`stratified_sample`, rotular os pontos no Janus,
  `accuracy`, Olofsson et al. 2014: o Janus já é quase um TimeSync). A
  rotulação foi feita na 0.33.0 (fase 21); a amostra estratificada e a
  acurácia com as áreas ajustadas, na 0.37.0 (fases 29–32). As séries por STAC
  também foram feitas.

### Depois das fases 20–22 (2026-10-14)
- Vetores: desenhar acima de ~2 M vértices por quadro numa textura (hoje o
  resto espera um zoom maior); rótulos de texto dos elementos no mapa; editar
  vértices de um polígono; salvar a ROI desenhada como vetor. **Feitos** os
  quatro (1.12.1; ver "Vetores: OGC, ROI salva e editada...").
- Extração: perfis ao longo de linhas (o transecto já segue uma linha, fase
  28; falta extrair todas as linhas de uma camada); percentis além da média
  dos polígonos. **Feitos**: os perfis de todas as linhas (1.12.1) e os
  percentis (Zonal statistics over time, fase 45).
- ~~Interpretação: confiança do rótulo, dois intérpretes no mesmo arquivo,
  vários eventos por ponto (como o TimeSync: segmentos com rótulo).~~ — feito na
  0.37.0 (fase 31; segmentos com rótulo não: ver "Depois das fases 29–32").
- Animação: os painéis de mapa lado a lado num quadro só; a série do pino no
  canto do quadro.
- Fora: `zeit.ai` (PyTorch), `zeit.plot` (é o próprio Janus), `compute_indices`
  (índices novos ficam melhores na GPU), `harmonize`/`regularize` (só com STAC).
  Depois vieram os índices da biblioteca (fase 39), o Regularize (fase 40) e o
  Harmonize (1.8.0).

### Depois das fases 29–32 (validação, 2026-10-14)
- A passada dos estratos é sequencial (225 Mpx em 2,3 s; um mapa do Brasil
  inteiro a 30 m, ~10 Gpx, levaria ~2 min): faixas em várias threads, cada
  uma com o seu leitor, e um escritor em ordem. **Feito em parte** (1.0.0): as
  classes e as contagens de cada faixa rodam em paralelo; a leitura segue faixa
  a faixa.
- Desenho de resposta mais rico: segmentos com rótulo como o TimeSync
  (vértices na série), a unidade de avaliação em bloco 3 × 3 (hoje só o
  pixel, como pedido), uma amostra sistemática ou aleatória simples, e a
  amostragem em dois estágios.
- Estimadores de mais coisas: a área de cada transição entre duas datas de um
  mapa categórico (**feito** na fase 10, 1.11.0); a área por classe *e* ano (não
  só a mudança); a acurácia por nível de confiança do rótulo.
- Rótulos de vários intérpretes ao mesmo tempo no mesmo arquivo de uma pasta
  compartilhada (hoje: cópias e junção por ponto).
- ~~A galeria de recortes com o basemap de alta resolução de cada ano (Esri
  Wayback) quando houver.~~ — feita na 1.18.0.

### Depois da fase 39 (calculadora, 2026-10-25)
- Medido: os 184 índices que o `spyndex` calcula na mesma grade, todos a no
  máximo 3e-7 (relativo) dele e com o mesmo no data, em metade do tempo; as
  reduções iguais às do xarray (até 2,4e-7), de 1× (`count`) a 8× (`median`)
  mais rápidas, e o `percentile` 100× (o `quantile` do xarray ordena tudo).
  Scripts: `tools/bench_calc_vs_originals.py`, `bench/calc-vs-originals.json`.
- O que tornou a redução real 6× mais rápida (`count` de 107 datas no
  overview: 12,2 → 2,05 s; um pixel 3,3 → 0,4 s):
  - fonte `SimpleSource` quando o no data é NaN (o `ComplexSource` com
    `NODATA` testa cada valor e é várias vezes mais lento);
  - `GDAL_MAX_DATASET_POOL_SIZE` acima do número de arquivos da série (no
    padrão, 100, uma série de 107 datas reabre arquivos a cada bloco, ~0,46 ms
    por fonte e bloco); o app o põe na metade do limite de arquivos abertos;
  - blocos do VRT de redução com 32 MB de fontes no máximo (128 px para 428
    fontes), e a redução bloco a bloco com acumuladores fixos (Welford sem
    desvios, mediana e percentil por `select_nth_unstable`);
  - a leitura de um VRT da calculadora em faixas de linhas de blocos, uma por
    thread (até 8), cada uma com o seu dataset, com janela em ponto flutuante
    (`GDALRasterIOEx`) para dar os mesmos pixels que uma leitura só.
- O limite que ficou: o pool de datasets do GDAL (proxy pool) tem uma trava
  global, e mais threads além de ~4 quase não ganham. Um avaliador próprio dos
  VRTs do Janus (ler os arquivos da série direto, sem o VRT do GDAL no meio,
  como o leitor das séries já faz) tiraria a trava e o XML do caminho. **Feito**
  (`calc::eval`, 1.11.0; ver "Fase 10, o leitor da calculadora...").
- Fase 39b concluída: os operadores no tempo contra o xarray/pandas numa série
  irregular de 64 datas (`bench/calc-vs-originals.json`, "time"): iguais (até a
  precisão simples), mais rápidos nas reduções, mais lentos numa série devolvida
  inteira (`s - mean(s)`: o xarray subtrai na memória, o Janus grava e lê 64
  arquivos). Uma redução lida por várias datas era recalculada a cada data
  (7.8 s em 64 datas); agora é gravada uma vez quando o resultado vai a GeoTIFFs
  (0.6 s). O Live usa o mesmo `reduce_dates` sobre as datas já lidas.

### Menu Tools pela pergunta, não pela família do método (2026-10-29)
**Feito (2026-11-01, sem versão)**: as categorias da tabela abaixo nos
`tools.json` (o do Janus e o da ponte, `tests/data`) e nos `MANIFEST` da ponte
(`tools/zeit_bridge`); a ordem do menu é `janus_zeit::CATEGORIES`; Regularize,
Speckle filter e Reproject no fim de Data preparation, a calculadora e Tasks
no fim do menu; Texture (GLCM) junto de SNIC em Spatial pattern analysis; o
menu Validation chama-se "Validation & uncertainty"; paleta, `docs/usage.md`
e os guias do site com os caminhos novos.

Hoje as categorias do Tools são famílias de método (Preprocessing, Indices,
Trend, Phenology, Change detection, Classification, Segmentation), e quatro
ferramentas ficam soltas no fim do menu (Regularize, Speckle filter,
Reproject/resample/clip, Raster calculator). Proposta aprovada: agrupar pela
pergunta do usuário, na ordem de um fluxo de trabalho.

| Categoria | Ferramentas que já existem |
|---|---|
| Data preparation | Tmask, Smoothing, Regularize series, Speckle filter, Reproject/resample/clip |
| Spectral analysis | NDFI, Spectral unmixing (endmembers / spectrum) |
| Temporal dynamics | Phenology, Mann-Kendall, AR(1) trend (remotePARTS) |
| Change detection | as 12 de hoje (LandTrendr, Recovery, CCDC, CCDC sintético, S-CCD, BFAST, BFAST Lite, BFAST Monitor, BEAST, CODED, EWMACD, Agreement) |
| Spatial pattern analysis | Emerging hot spots (sai de Trend), SNIC |
| Classification & pattern recognition | TWDTW, SOM, Post-processing, Deep learning |
| Validation & uncertainty | o menu Validation de hoje (amostra, interpretação, acurácia, área) |

- Ganhos: Phenology deixa de ser um submenu de uma ferramenta só; os
  itens soltos entram em Data preparation (no fim do menu ficam só a
  calculadora e Tasks); Emerging hot spots fica com o que é espacial.
- **Validation continua menu de topo**, só renomeado para "Validation &
  uncertainty": é um fluxo (projeto, painel, interpretação), não uma janela de
  ferramenta, e dentro de Tools ficaria escondido.
- **Não pôr no menu o que não existe.** A harmonização de sensores já
  existe no Zeit (fase 16: `bandpass_adjust`, o HLS no `build_time_series`),
  falta só expô-la no Janus (Data preparation). **Feito (2026-11-02, sem
  versão)**: Tools > Data preparation > Harmonize sensors
  (`janus_zeit::harmonize`, `harmonize_ui.rs`, a ferramenta `harmonize` do
  MCP): as retas do HLS v2.0 por unidade do Sentinel-2 (2A, 2B, 2C; sem
  unidade, a da 2A) e, se pedido, as de Roy et al. 2016 para o Landsat 7 e
  4-5; o sensor de cada data pelo item STAC que o VRT guarda (`STAC_ITEMS`)
  ou pelo nome do arquivo, ou escolhido; HLS recusado; o NIR largo (B08) fica
  como está; valores em reflectância ou × 10000 (achado como o `scale="auto"`
  do Zeit); juntar com outra série aberta na mesma grade (bandas em comum
  por papel, nas unidades da primeira), como a lista de cubos do Zeit. Da proposta faltavam (o Random
  Forest saiu na 1.7.0; os outros dois seguem em aberto): agrupamento
  espacial além do Gi* dos hot spots (LISA, Moran local), classificação de ML
  clássica (Random Forest a partir de pinos/amostras; hoje só deep learning)
  e índices espectrais como ferramenta (hoje vêm da biblioteca ao abrir e da
  calculadora; talvez um atalho em Spectral analysis que abre a calculadora
  nos índices). Candidatos a fases; o Random Forest é o mais útil.
- **Onde mudar**: a `category` vem do `tools.json`, gerado pelo Zeit
  (`zeit_version` 1.7.0): mudar no manifesto do Zeit e regerar, para os dois
  ficarem iguais (não remapear só no Janus). As ferramentas nativas do Janus
  (Regularize, Speckle, Reproject) precisam de uma categoria também, hoje são
  botões fixos em `tools_menu` (`crates/janus-app/src/zeit.rs`).
- Acompanha: a paleta de comandos (categorias), os testes de UI que passam pelo
  menu (`shots_menu`), `docs/usage` e os guias do site que citam caminhos
  "Tools > Trend > …".
- Fazer depois da release 1.6.0 (o CI estava republicando a tag em
  2026-10-29), numa versão própria.

### Área de aplicabilidade completa, como o CAST (2026-10-29)
Referência: o tutorial do CAST
(https://hannameyer.github.io/CAST/articles/cast02-AOA-tutorial.html; Meyer &
Pebesma 2021). Entra em "Validation & uncertainty" do menu novo (acima).

**Feito (2026-11-01, sem versão)**, itens 1, 2, 4 e a distância de Mahalanobis
do 5 (o Zeit já tinha `error_profile`, a curva monótona no `zeit-core` e a
Mahalanobis): a LPD no Janus (`aoa::di_lpd`, mapa `lpd` com o checkbox *Local
point density*); o perfil de erro guardado no modelo
(`aoa::Profile`, das predições da validação por lugares que o treino já separa:
`Trained::held_out` nas redes, `TrainedForest::held_out` no Random Forest), seu
gráfico na aba Apply e o mapa `accuracy` (acurácia esperada dentro da AOA); a
opção de Mahalanobis no treino (`TrainConfig::aoa_mahalanobis`, o
branqueamento guardado no modelo; recusada com valores colineares, como as
lacunas preenchidas de uma série, e então a euclidiana, dito no log);
"Validation & uncertainty > Area of applicability (AOA)..." abre a aba Apply
com *Only the area of applicability* (`apply::map_aoa`, sem rodar a rede).
Falta: o kNNDM (fica com a validação cruzada espacial, abaixo; **feito** na
1.7.0) e a AOA do Presto (entradas do encoder).

O que já existe:
- Janus: `crates/janus-ml/src/aoa.rs` (DI e AOA por `zeit_core::aoa`), só para
  TempCNN e L-TAE, um checkbox "Area of applicability" na janela de Deep
  learning; o threshold pelo DI de cada amostra até a mais próxima de *outro
  lugar* (polígono, pino), como folds espaciais; as variáveis pesam igual (as
  redes não têm importância).
- Zeit: `zeit.train_di` / `zeit.aoa` (`zeit/_aoa.py`, `zeit-core/src/aoa.rs`),
  iguais ao CAST 1.0.4 até 1e-13, com folds, **LPD** (`lpd=True`) e **pesos
  pela importância** (`feature_importances_` do modelo de
  `zeit.train_classifier`). Só a distância euclidiana (a de Mahalanobis do
  CAST não foi portada).

O que faltava, e onde (1, 2, 3 e 5 feitos na 1.7.0; do 4 falta o Presto):
1. **LPD no Janus** (só Janus): `zeit_core::aoa::di` já calcula; o Janus
   passa `lpd = false` (`aoa.rs`, `di`). Um mapa a mais: quantas amostras de
   treino sustentam cada pixel.
2. **Perfil de erro pelo DI** (`errorProfiles` do CAST; **Zeit primeiro**,
   depois o Janus): o erro das predições fora do fold em função do DI,
   ajustado como uma curva que só cresce (o CAST usa um modelo com forma
   restrita), e o mapa de erro (ou de acurácia, para classes) esperado. Não
   existe nem no Zeit. No Zeit: `zeit-core` (a curva monótona e a aplicação
   por pixel) + `zeit.error_profiles` no Python, comparado ao CAST no R. No
   Janus, para as redes, as predições do conjunto de validação que o treino
   já separa (treinar k vezes é caro). É o ganho principal: um mapa contínuo
   de incerteza, não só dentro/fora.
3. **Pesos pela importância no Janus** (Janus; o Zeit já tem): só com uma
   classificação clássica no Janus (o Random Forest do backlog, com a
   importância por permutação ou a do modelo). Até lá as redes pesam igual.
4. **AOA como item próprio** em "Validation & uncertainty" (Janus): DI, AOA,
   LPD e erro esperado de um modelo treinado, em vez do checkbox escondido;
   também para Presto (as entradas do encoder) e, quando houver, o Random
   Forest e a classificação dos embeddings.
5. Opcional (**Zeit**): folds espaciais pelo kNNDM (Linnenbrink et al. 2024,
   do CAST: folds cuja distância até o treino imita a da área a predizer), no
   lugar de "um lugar por fold"; e a distância de Mahalanobis.

Como nas outras fases: implementar pelos artigos (o núcleo do Zeit é
GPL-3.0-or-later; não traduzir o código do CAST) e medir valores e tempo contra o
`CAST::aoa` / `errorProfiles` / `knndm` no R.

#### Validação cruzada espacial, como o blockCV (2026-10-29)
Referência: Valavi et al. 2019, *blockCV* (MEE 10:225, doi
10.1111/2041-210X.13107): folds separados no espaço (blocos em grade ou
hexágonos, distribuídos ao acaso, em sequência ou em xadrez, equilibrando as
classes), por buffer (deixar um de fora, sem os vizinhos a menos de uma
distância), por agrupamento no espaço das variáveis (k-means), o **alcance da
autocorrelação** das variáveis (variograma) para escolher o tamanho do bloco, e
olhar os folds no mapa.

- **Problema que já existe no Janus**: a validação do treino das redes
  (`crates/janus-ml/src/train.rs`, `split`) sorteia *pixels* por classe; os
  pixels de um mesmo polígono caem no treino e na validação, e a acurácia de
  validação (e a parada antecipada) sai otimista. Correção mínima, sem nada
  novo: separar por lugar (polígono, pino), como a AOA já faz. **Feito
  (2026-11-01, sem versão)**: `train::split_by_place` (o do Random Forest,
  movido para `train.rs`) nas redes de pixel (TempCNN, L-TAE, Presto); o modelo
  guarda `samples.split` ("places", "samples", "patches" no U-TAE) e a janela o
  diz ao lado da acurácia. Depois: blocos
  espaciais e kNNDM como opção ("Validation: random | places | spatial blocks |
  kNNDM").
- O tamanho do bloco pelo alcance da autocorrelação: o Zeit já ajusta
  correlação espacial (o `fitCor` do remotePARTS, `zeit-core` spatial);
  reaproveitar. O Janus mostra os folds sobre o mapa (o que o blockCV faz com
  gráficos interativos é natural aqui).
- Os folds espaciais servem para escolher o modelo e calibrar a AOA e o perfil
  de erro (acima). **Não substituem** a acurácia da amostra probabilística
  (fases 29–32, Olofsson et al. 2014), que continua sendo a estimativa da
  acurácia do mapa (Wadoux et al. 2021: a validação cruzada espacial não é a
  medida certa da acurácia de um mapa). O Janus deve dizer isso onde mostrar
  a acurácia da validação cruzada.
- No Zeit primeiro (uma função de folds: blocos, buffer, agrupamento, kNNDM;
  ver o IDEAS.md do Zeit), o Janus usa.
- **Feito (2026-11-01, sem versão)**: o `spatial_folds` do Zeit portado para
  Rust no janus-ml (`folds.rs`: blocos hexagonais ou quadrados ao acaso, em
  linhas ou xadrez, buffer, k-means dos valores, kNNDM; `cluster.rs`: k-means
  e Ward), com o kNNDM e o variograma do zeit-core. Os mesmos blocos, buffers e
  grupos de Ward do Zeit, o kNNDM com o mesmo W e 2-3x mais rápido
  (`tests/folds_zeit.rs`). **Validação cruzada das redes feita (2026-11-02,
  sem versão)**: com folds, *Cross-validate: a network for each fold*
  (`TrainConfig::cross_validate`, `train::cross_validate`): cada fold previsto
  por uma rede treinada nos outros (parando cedo em lugares inteiros dos seus
  próprios folds, nunca no fold que prevê), a acurácia e o perfil de erro da
  AOA a partir delas; a rede guardada treinada depois, validando num fold. Na janela de classificação, *Validation*: lugares
  ao acaso, blocos (tamanho pelo alcance da autocorrelação), buffer, clusters,
  kNNDM; a floresta faz validação cruzada em todos os folds e as redes validam
  num fold; a AOA usa os folds como o CAST; *Show the folds on the map* abre os
  folds como camada (GeoPackage); a nota de Wadoux et al. 2021 junto da
  acurácia. kNNDM e clusters no espaço das variáveis (feito 2026-11-02):
  *Measured: on the map | between the values*, o `space` do Zeit (o kNNDM
  das séries dos lugares a ~1000 pixels da área, padronizadas pelos lugares;
  os clusters das posições ou dos valores; sem escolha, cada método o seu de
  antes).
- **Validação cruzada por padrão, para quem não conhece os conceitos (feito
  2026-11-02, sem versão)**: a janela de classificação abre com *kNNDM*
  (*recommended*) e, nas redes, *Cross-validate* ligado; se os folds não saem
  (poucos lugares), o treino avisa e volta a lugares inteiros ao acaso. A
  checagem das amostras, ao juntá-las, valida de novo as florestas rápidas em
  folds kNNDM (com 10 lugares ou mais): 5 pontos abaixo da validação por
  lugar, "amostras um pouco agrupadas"; 10, "agrupadas" (o mapa longe delas
  vai pior; amostrar onde faltam); o resumo mostra a acurácia "far from the
  samples". Na aba Model, *What this means* (`ml_advice.rs`): o veredito
  (bom ≥ 85 %, razoável ≥ 70 %) e como foi medido, o intervalo com menos de
  100 amostras, as classes fracas e com o que se confundem (o que fazer), a
  rede que decorou as amostras, o out-of-bag da floresta muito acima da
  validação espacial, o kNNDM sugerido se a validação não foi espacial, e a
  acurácia do mapa por amostra probabilística.

### Visualizações depois da 1.6.7 (2026-10-31)
O que funcionou: visões ligadas ao mapa que respondem uma pergunta simples (o
mapa de similaridade: "onde mais isso aconteceu?"). O que não funcionou e foi
tirado antes de entrar numa versão: o **cubo espaço-tempo em 3D** (volume, depois
bloco/superfície/fatias: "achei ruim") e a **matriz de recorrência** (difícil
de ler; virou o mapa de similaridade). Não propor de novo gráficos abstratos. O
cubo 3D voltou em 2027-01-01, a pedido, como ferramenta de análise: fases 64–71.

Já existem: swipe, lupa, RGB de três datas, composição, diferença, transecto
(Hovmöller), Seasonal, Cycles, Bands, Atlas, Similarity, fenologia (ferramenta
do Zeit). Ideias, na ordem de valor (todas feitas ou já existentes, 1.7.0):

1. **Mapa de "quando verdeja"** (fase harmônica; o primeiro a fazer): para cada
   pixel, o primeiro harmônico anual (somas de v·cos e v·sin do dia do ano,
   sobre as datas válidas da estação); cor HSV com matiz = o mês do pico,
   saturação = a amplitude, brilho = a média. Uma soja de setembro e um milho
   safrinha em cores diferentes, a floresta escura e sem cor (verde o ano
   todo), a pastagem pálida. Um modo de mapa no shader, como a similaridade;
   legenda circular dos meses. Precisa de várias datas por ano (como Seasonal).
   **Feito (sem versão)**: Display → *Seasonal peak (when it greens)*,
   `--mode phase[,even]`. Ajuste por mínimos quadrados (`m + a cos θ + b sin θ`,
   não as somas simples: as datas irregulares e as nuvens não puxam o pico), 6
   datas no mínimo e o determinante da matriz normal sobre n ≥ 0,02 (0,25 com o
   ano todo coberto); o brilho começa em 1/4 (o matiz ainda se vê nos pixels de
   média baixa). Atenção: as datas da GPU são anos desde a primeira data, não
   anos decimais; o shader soma a fração do ano da primeira data. No s2ro
   (Sentinel-2 de Rondônia, 94 de 107 datas entre maio e setembro) a floresta
   sai com pico em março/abril (o mínimo de setembro), a pastagem mais pálida.
   Testes: GPU × CPU (`janus_gpu::phase`), o pico onde foi posto; etapa 225 do
   autoteste.
2. **Mosaico de datas** (small multiples): a vista atual em todas as datas, ou
   no mesmo mês de cada ano, numa grade; clicar numa miniatura vai à data.
   Mostra de uma vez onde há nuvem, quando algo mudou e quais datas estão
   limpas. As texturas do overview já estão na GPU.
   **Feito (sem versão)**: Analysis → *Dates* (`--analysis dates`), na CPU a
   partir do overview (mais simples que um alvo de GPU por miniatura; ~5 M
   pixels por vez, refeito no máximo 5 vezes por segundo ao mover o mapa);
   Value at date (cores ou classes da camada), "o mês da data mostrada em cada
   ano", "válidos pelo menos N %".
3. **Faixa de disponibilidade** sob o slider de datas: por data, a fração de
   pixels válidos (sem nuvem/no-data) na vista. Ajuda a escolher datas limpas e
   explica os buracos do gráfico. Barato.
   **Feito (sem versão)**: barras sob o slider (vermelhas abaixo de 50 %), ~3000
   pixels por data, refeitas quando a vista muda (no máximo 4 vezes por
   segundo); clique vai à data.
4. **Distribuição da ROI no tempo**: a mediana e a faixa p10–p90 dos pixels da
   ROI em vez de só a média; um desmatamento parcial aparece como a faixa
   abrindo enquanto a média mal se move. Conferir antes o que o gráfico da ROI
   já mostra (o p10–p90 existia no rs_gui).
   **Já existia**: o gráfico da ROI mostra a faixa p10–p90 por padrão
   (`roi_spread: 1`), e também box plot, leque (p10–p90, p25–p75, mediana) e
   densidade. Nada a fazer.
5. **Histograma ligado ao mapa**: selecionar um intervalo no histograma do
   painel Display destaca esses pixels no mapa (com dropdate: clicar em "2019"
   mostra tudo o que caiu em 2019). Conferir se já existe algo parecido.
   **Feito (sem versão)**: clique numa barra do histograma do Display destaca
   seus pixels (os outros em cinza escuro, no shader: `highlight` no uniforme,
   onde havia o padding), Shift + clique soma barras, Shift + arrastar um
   intervalo; a parcela dos pixels sob o histograma; `--mode NOME,highlight=A:B`.
   Vale também para a amplitude do modo *Seasonal peak*.

### Random Forest e pinos por classe (2026-10-31)
Pedido: o Random Forest do backlog ("Mais do Zeit"), funcionando com os pontos
que já existem no Janus, e uma forma de agrupar os pinos por classe.
**Feito (sem versão)**:
- `janus_ml::forest` (Rust puro, sem scikit-learn): CART com Gini, bootstrap,
  mtry = √p (sorteia mais quando os sorteados são constantes, como o
  scikit-learn), folhas puras ou de `min_leaf`; probabilidades = média das
  proporções das folhas (`predict_proba`); OOB; importância MDI (soma 1); uma
  árvore por tarefa do rayon, cada uma com sua semente (a mesma floresta com
  qualquer número de threads); formato binário próprio dentro do
  `.janusmodel` (o `Net::Forest` guarda a floresta onde as redes guardam a
  rede: `Ignored` do Burn). A validação separa **lugares inteiros**
  (`split_by_place`: os pixels de um polígono todos de um lado).
- Na janela (Tools > Classification, renomeada de "Deep learning"): primeiro
  da lista; árvores, mtry, folha mínima, profundidade; curvas de acurácia OOB e
  de validação pelas árvores; importância por data (barras) e por valor.
- **AOA pesado pela importância** (item 3 de "AOA" acima): `fit_weighted`.
- **Pinos por classe**: lista de classes (cores = as do mapa de classes),
  "New pins:" (o clique no mapa solta um pino da classe), pinos agrupados por
  classe (os sem classe com "All of them"), mudar de classe pelo menu, "Coloured
  by class"; o projeto e o undo guardam a classe de cada pino
  (`pin_classes`, `pin_class_list`). Um número de pino reaproveitado não herda
  a classe do anterior.
- Fontes: as mesmas das redes (rótulos da interpretação, projeto de validação,
  camada vetorial, pinos).
- **Benchmark** (`tools/bench_forest.py`, `bench/forest-vs-originals.json`;
  500 árvores, 4 threads no máximo): acurácia igual à do scikit-learn 1.6.1 e
  à do randomForest 4.7 do R (o motor do `sits_rfor`) dentro de um ponto;
  crescer 3,5× mais rápido que o scikit-learn e 2,5× que o randomForest em 1
  thread (19 s, 66 s, 47 s em 20 000 amostras de 64 valores), 5,4 s em 4
  threads (scikit-learn 16,7 s). O benchmark achou a predição lenta (cada
  amostra por todas as árvores tirava as árvores do cache): agora um bloco de
  256 amostras desce cada árvore, 549 → 345 ms (scikit-learn 321) em 1 thread,
  143 → 69 ms (95) em 4.
- Testes: `forest::tests` (aprende, importância, bytes, threads, lugares),
  `tests/ml.rs` (treino → arquivo → aplicação → AOA → pós-processamento),
  etapas 226-228 do autoteste (pinos soltos por classe, floresta, mapa).
- Importância por permutação (feito 2026-11-02): a do ranger (`importance =
  "permutation"`, sem escala), opcional (*by permutation too*; MCP
  `permutation_importance`), a mesma floresta com ou sem; ranger 0.18 no
  benchmark: mesma acurácia, Janus 2,8× mais rápido em 1 thread; com a
  permutação 39 s contra 93 s (ranger) e 126 s (randomForest), os mesmos 10
  valores mais importantes que o randomForest, 9 do ranger.

**Janela de amostras profissional (pedido 2026-10-31: "a barra vai aumentando
sem fim"; estatísticas em tempo real da qualidade das amostras; respeitar a
tela) — feito (sem versão)**: abas Samples / Model / Apply; Samples em duas
colunas quando cabe (janela de metade da tela, 440-860 px), cada lista numa
caixa de rolagem própria. `sample_check.rs`: a cada mudança das amostras (350
ms de pausa, numa thread; cache das séries por pixel: um pino novo lê só ele),
florestas rápidas em validação cruzada **por lugar** (`forest::cross_predict`,
GroupKFold de 5, 60 árvores): acurácia estimada (e a curvinha dela conforme as
amostras crescem), acurácia por classe e "confundida com", amostras que
parecem de outra classe (anel vermelho no mapa), pixels compartilhados (com
classes diferentes: erro), classes com poucas amostras ou poucos lugares,
desbalanço, deixadas de fora; série típica de cada classe (média e p10-p90 por
data, em quadriláteros: o egui_plot só preenche polígonos convexos); a tabela
das amostras virtualizada (filtro, ordem, ir, mudar classe, remover); o
veredito do último pino. Autoteste 229-230 (um pino com a classe errada é
apontado). `--window classification`, `--pin X,Y,CLASSE`.

**Próximas (propostas pelo usuário em 2026-10-31; as duas feitas)**:
- ~~**Uma janela de classificadores em geral**~~ (feito, 2026-10-31): a aba
  Method escolhe entre Random Forest e redes, TWDTW (padrões = média de cada
  classe), o classificador dos embeddings e SOM; TWDTW e embeddings estimados
  nas amostras por lugar, ao lado do forest. ~~Falta: k-means; nomear os
  clusters do SOM pelas amostras~~ — **feito (2026-11-02, sem versão)**: a
  ferramenta **k-means** (`janus_zeit::kmeans`, nativa, depois da ponte: o
  k-means++ e o Lloyd de `cluster.rs`, a melhor de *Starts* partidas, ajustado
  na mesma amostra do SOM e com as lacunas preenchidas igual; clusters em
  ordem da média dos centros) entra na janela de classificação ao lado do SOM
  (*Without samples*) e no menu Tools. Os dois **nomeiam os clusters pelas
  amostras**: `JobSpec.samples` (os pixels das amostras da janela, até 200 por
  lugar e 20 000 no todo) lidos pelo próprio job como a rodada lê a área (a
  amostra cai no cluster que o seu pixel tem no mapa); cada cluster recebe a
  classe da maioria (cada lugar pesa 1), "A or B" sem dois terços, "Cluster k,
  no samples" sem amostras; `class_samples` na saída. Contra o scikit-learn
  1.9 (`tools/bench_kmeans_vs_sklearn.py`): a mesma partição (ARI 1,0 e
  0,99996) e inércia (4e-8), 1,2× mais rápido em 1 thread e 1,5× em 4, depois
  de: distâncias em 8 somas (vetorizáveis) com AVX2 escolhido em tempo de
  execução (sem FMA: os mesmos bits em qualquer CPU), os candidatos do
  k-means++ medidos numa passada só e as somas dos centros na passada da
  atribuição (blocos fixos de 4096: os mesmos bits com qualquer número de
  threads). Autoteste 233 (k-means na janela, os pinos Early/Late nomeiam os
  clusters).
- ~~**Servidor MCP do Janus**~~ (feito, 2026-10-31: 19 ferramentas, mcp.rs; ferramentas sobre mapas, polygonize, rasterize, speckle, areas, TempCNN/L-TAE e a janela aberta recebendo os resultados pela inbox; 2026-11-02: Presto e U-TAE no train_classifier, stac_catalogs, stac_search, stac_series (abrir, baixar, composições BAP/greenest/medoid/mediana), describe_vector e vector_series, mcp_more.rs: 25 ferramentas) (`janus mcp`, stdio): a calculadora raster, as
  ferramentas que o CLI já roda (`--window NOME-run`: regularize, speckle,
  warp, polygonize, rasterize, zonal, areas, as do Zeit), abrir/inspecionar
  séries, treinar e aplicar classificadores, estatísticas de pinos/ROI;
  resultados como arquivos (e o app aberto acompanhando, como o Terraflux).

### Grupos do Atlas, nomes das classes, a camada de cima, datas soltas (2026-11-03, 1.10.0)
Pedidos do usuário: "por que no Atlas eu só posso criar 3 classes e o Find
groups também só cria 3?"; trocar o nome das classes do k-means no Display ("de
forma geral"); com a série original ligada e o k-means por cima, o gráfico
continuava o da série ("a visualização gráfica deve sempre seguir a camada que
está aparecendo por cima"); arquivos abertos juntos viram uma série só e não dá
para ver mais de um ao mesmo tempo nem desacoplar um "puxando ele para fora".
**Feito (1.10.0)**:
- **Atlas**: o campo *Groups* (3 no início, de 2 a 10) é quantos grupos o *Find
  groups* acha (k-means) e quantos se pode desenhar com o mouse; nomes A a J,
  dez cores (as três primeiras da paleta categórica, depois as do Tableau 10
  menos parecidas com elas); baixar o número abaixo dos grupos que já existem
  não apaga nenhum. `--analysis atlas,groups=N`.
- **Nomes das classes de um mapa de classes** (k-means, SOM, Random Forest,
  redes...) editáveis na legenda (Display e a linha em Layers): o Pixel values,
  as estatísticas, as áreas e o projeto usam o nome novo (não é gravado no
  GeoTIFF). As séries categóricas já tinham os nomes editáveis; um estilo dado
  a uma camada que acabou de abrir (as classes ainda não achadas) agora espera
  por elas em vez de se perder (vale também para o projeto reaberto).
- **O painel do gráfico segue a camada de cima**: um mapa de uma rodada visível
  por cima da série ativa põe o *Pixel values* no lugar do gráfico (a prévia de
  uma ferramenta não conta); escondido ou movido para baixo da série, o
  gráfico volta.
- **Datas soltas da série** (`split.rs`): numa série aberta (a setinha), uma
  data arrastada para fora das linhas da série vira uma camada própria e a
  série é aberta de novo sem ela, com o mesmo nome (só em séries de arquivos
  separados); *Split into layers* no menu da série faz isso com todas as datas,
  num grupo com o nome da série, que fecha. As camadas novas levam as cores da
  série: o colormap, o intervalo como a série o mostra (fixado, para que datas
  lado a lado se leiam igual) e os nomes das classes. Um arquivo por vez (uma
  fila de passos: abrir, abrir de novo, fechar).
- Autoteste: 184 (o mapa por cima, escondido, embaixo), 233 (o k-means sobre a
  série, um cluster renomeado no Pixel values), 234-236 (uma data de D
  arrastada para fora, com a classe 3 renomeada; o resto em camadas, 7 no
  grupo, as 8 visíveis).

### Fase 10, o leitor da calculadora e a auditoria do layout (2026-11-03, sem versão)
Pedido do usuário depois da 1.10.0: "Fechar a v1.10.0 […] A fase 10 do plano […]
O avaliador próprio da calculadora […] A auditoria de layout […] pode usar
sub-agentes para as fases diferentes". Três sub-agentes, cada um num worktree e
nos seus núcleos (3 + 3 + 2, oito no total); as branches rebaseadas sobre a
main, sem conflito a não ser os blocos do autoteste (240-249 e 250-258). A CI da
1.10.0 (build da tag e da main, site) passou, e o release tem os três
instaladores.

**Fase 10 — Transições entre duas datas e estimadores assistidos por modelo.**
A área de cada transição i→j entre dois mapas de classes (duas datas de uma
série categórica) com IC, pela amostra estratificada (Olofsson et al. 2014;
Stehman 2014: os estratos não precisam ser as transições). A referência de cada
ponto em cada data vem do rótulo e dos seus eventos datados, e a área mapeada
de cada transição é contada pixel a pixel dentro dos estratos. Os estimadores
direto, de diferença e de razão (Stehman 2013; McRoberts et al. 2018) ficam à
escolha no projeto; com estratos diferentes do mapa, os assistidos por modelo
estreitam os intervalos das mudanças raras. Estão em `crates/janus-validation`
(AreaEstimator, mapped_transitions, transitions.rs), no
`zeit.accuracy(estimator=)` e no novo `zeit.transitions`, na aba Accuracy
(combo do estimador, tabela de transições com ± IC), no relatório (seção e
`transitions.csv`) e no Copy Python. Batem com o pacote survey 4.5 do R como
caixa-preta a 1e-10 (`make_survey_fixtures.R`, `tests/survey_parity.rs`,
`test_accuracy_survey.py`). Autoteste 240-244.
- O Zeit era mais lento que o R no próprio benchmark (0,73-0,85 s contra
  0,42-0,51 s, 2048² px): cada etapa relia os três rasters pelo dask (os
  unique, os pontos, um `(codes == c).sum` por transição). Agora um mapa de
  classes inteiras de até 2^26 px é lido uma vez para a memória e contado com
  poucos bincount (classes, pares em int32, pixels por estrato e linha), sem a
  cópia float com NaN; os maiores seguem preguiçosos. 0,18-0,21 s contra
  0,40-0,48 s do survey + terra (1,9-2,7×), os mesmos números a 7,6e-15; no
  4096² em memória, de 1,3-1,9 s para 0,57-0,83 s (o Janus conta em 0,22 s; o
  resto do caminho seria Rust no zeit-core). `accuracy`, `sampling_design` e
  `stratified_sample` ganham igual.
- Janus 3874a7e, 28cf5e4, 2625ac9, 9e26048; Zeit 6c07a13, c7e198c, cd9f969.

**O leitor próprio da calculadora (calc::eval).** Os VRTs da calculadora passam
a ser lidos pelo próprio Janus, direto dos arquivos de cada data, sem o VRT do
GDAL no meio (o pool de datasets sob um lock do processo e o XML a cada
leitura). Os valores são os do GDAL bit a bit: as janelas das fontes
(GetSrcDstWindow), o no data e a escala (VRTComplexSource) e a leitura pelos
blocos com vizinho mais próximo foram portados à risca. Uma leitura que só
amostra pixels da grade é feita em partes de blocos inteiros dos arquivos, cada
bloco lido por uma só thread, nas threads de processamento (oito no máximo).
Vale para o mapa, o gráfico, os pins, o Live, os estágios gravados em GeoTIFF e
os COGs (agora calculados uma vez, não duas). O GDAL continua lendo o que não é
coberto (arquivo na rede, outro tipo de VRT). De propósito, uma banda de uma só
fonte com overviews, vista de longe, agora mostra a expressão (o GDAL mostrava
a overview do arquivo: `x * 2` como `x`). Nas 107 datas do guia, com 3 threads:
a contagem no mapa de 2,6 s para 0,8 s, a série de um pin de 1,1 s para 0,09 s,
a mediana gravada como COG de 3,7 s para 1,1 s; contra o xarray, as reduções
2,9 a 12 vezes mais rápidas (a parte do spyndex não foi refeita: o spyndex não
está instalado aqui). O que mais pesava: a busca de overviews do GDAL em cada
abertura de cada thread (~400 ms), agora uma vez por VRT. Testes em
`tests/calc_eval.rs` (12 pedidos contra GDALRasterIOEx, todo tipo de fonte) e
autoteste 250-251. Resta: o calc_eval imprime "ERROR 5 … Illegal band #" do GDAL
ao sair (um VRT reprojetado fechando; o teste passa). 66b40ce, 80a52cb.

**Auditoria do layout polida.** O texto cortado de propósito, com o texto
inteiro no hover, agora é marcado onde é desenhado (`cut_on_purpose`,
`fit::truncated`, `fit::cell`) e não entra no relatório; acabou o palpite da
menor fonte, que escondia cortes reais. Um achado só conta quando duas passadas
seguidas o mostram, as passadas descartadas são puladas e a sobreposição é
comparada linha a linha. Layers passa a ser auditado em todos os tamanhos.
Consertos nas fontes grandes e nos painéis estreitos:
- as linhas da Análise (Datas, Sazonal, Dispersão, Bandas, Atlas), a barra do
  gráfico e as Classes do teste de tendência quebram um widget por vez
  (`fit::wrap_before`);
- os gráficos têm pelo menos oito linhas de altura; o plano do Atlas nunca tem
  altura negativa (era um panic em debug) e o texto de progresso quebra;
- as legendas das Datas usam a fonte da interface; o filtro de Files e o campo
  do Go to são tão largos quanto a dica; a paleta mostra 12 linhas;
- o selo de Layers some antes de cobrir o nome, e os nomes cortados aparecem
  inteiros no hover.
No tour das fontes em s2ro, de 10 a 28 px: de 24 para 0 achados (modern) e de 35
para 0 (classic). Fica de fora o ponto cego das abas do dock, que rolam na
horizontal (o que passa da largura não é cobrado ali: a árvore de Files, as
colunas de Statistics, a Help). 7a945cd.

Verificação na main juntada: fmt e clippy do workspace limpos, testes de
janus-app, janus-cube e janus-validation passando, autoteste da interface
completo (release, 8 threads) `OK (43.7 s)`.

### Vetores: OGC, ROI salva e editada, perfis, rótulos, camadas grandes e alertas (2026-11-04, sem versão)
Pedido do usuário depois da 1.11.0: "pode implementar essas aqui": salvar a ROI
como vetor, rótulos por uma coluna, perfis de todas as linhas para CSV, desenhar
camadas muito grandes, editar os vértices da ROI, comparar com alertas oficiais
(DETER, GLAD, RADD) e camadas OGC. Três sub-agentes na primeira leva, cada um
num worktree e nos seus núcleos (3 + 3 + 2); os alertas numa segunda leva,
depois do OGC (o DETER vem por WFS). Os blocos do autoteste reservados antes
(8502e0f): 260-269 ROI e perfis, 270-279 rótulos e camadas grandes, 280-289 OGC,
290-298 alertas, o fim em 299. A CI da 1.11.0 (build da tag e da main, site;
testes, wheels e docs do Zeit) passou, e o release tem os três instaladores.

**Camadas OGC (feito):** File → Add web layer... (também no + Add das Camadas e
na paleta): a URL de um servidor ou um preset (TerraBrasilis: DETER e PRODES;
IBGE; uma OGC API de demonstração), o serviço achado pela URL ou escolhido (WMS,
WMTS, WFS, OGC API - Features), as camadas listadas com título, resumo e filtro
(as 10 178 do IBGE). Um mapa (WMS/WMTS) vira camada da ordem de desenho,
desenhado como o basemap (um GetMap por tile em Web Mercator pelo driver WMS do
GDAL), com opacidade, transparência e TIME (o padrão do servidor, uma data
digitada, a data da série ou até ela: o PRODES anual acumulado acompanhando o
slider), o crédito no mapa e nas exportações. Feições (WFS/OGC API) da área
visível, da ROI, da camada ativa ou da camada toda, entre duas datas e com
filtro, paginadas até um teto (avisado no nome e numa notificação), baixadas
numa tarefa (Tools → Tasks, com cancelar) para um GeoPackage do cache (12 h) que
abre como camada vetorial: tudo de vetor funciona nela. Projetos guardam os dois
(o GeoPackage que sumiu é baixado de novo); `--web-layer` para as capturas.
Contra o Python: as mesmas 55 feições do DETER 2023, as 2 do IBGE e os 25 lagos
do pygeoapi que o geopandas, o OWSLib e o requests trazem, no tempo do geopandas
(4,5 s, 4,3 s, 0,8 s; os dois usam os drivers do GDAL); um tile WMS do DETER
igual pixel a pixel a um GetMap direto. API `janus_geo::ogc::fetch_features`
reutilizável pela fase de alertas (DETER/GLAD/RADD). Self-test 280-289 num
servidor OGC local.

Faltou: ~~as capabilities passadas do diálogo ao driver WFS~~ (feito
2026-11-04: 3,7 s → 1,4 s no IBGE), ~~um WMTS ao vivo~~ (feito: GIBS da NASA), ~~reabrir um projeto com camadas web~~
(feito), ~~GetFeatureInfo~~ (feito), zoom para a extensão de um mapa, a auditoria de
layout do diálogo novo (estes dois seguem em aberto).

**Vetores: ROI salva, vértices e perfis de todas as linhas (feito).** A ROI não
se perde mais ao fechar: View → *Save ROI as vector...* (e a paleta) grava um
GeoPackage ou GeoJSON no CRS da camada ativa (anéis aninhados por profundidade,
buracos mantidos; campos `name`, `layer`, `pixels`), opcionalmente aberto como
camada; Alt+clique nele refaz a mesma ROI, os mesmos pixels. *Edit ROI vertices*
(Shift+R): arrastar um vértice, puxar o ponto do meio de uma aresta para inserir
um, clique direito ou Delete para remover; cada mudança é um passo do Undo; um
polígono de camada tomado como ROI se edita igual, sem tocar no arquivo (modesto
de propósito, não é editor de SIG). *Profiles of every line...* no menu de uma
camada de linhas: cada linha amostrada a cerca de um pixel como o transecto (o
mesmo `sample_line`), todas as datas ou um intervalo, lida só nas janelas de até
128 px em volta das amostras, uma data por thread, como tarefa com progresso e
cancelamento; CSV longo e, se pedido, largo. Contra shapely + rasterio (200
linhas, 4096² × 12 datas): 2 822 100 linhas, mesmos pixels e valores float32 bit
a bit, distâncias a 5 µm; 0,72 s (3 threads) contra 3,6 s (numpy, cada data
inteira) e 71 s (`src.sample`); o CSV em 0,77 s contra 9,9 s do pandas. A ROI
salva, relida pelo geopandas e queimada pelo rasterio, dá os mesmos 5 146 615
pixels. Distâncias em metros também num CRS geográfico sem código EPSG (o WKT de
um VRT; vale para o transecto). Autoteste 260–267; guia maps-to-numbers seção
09.

Faltou: ~~saída em shapefile~~ (feita, 1.14.0); o tempo no build release sobre os dados do guia.
Visto e não investigado: a captura com `--roi` e o mapbiomas_grid (um mapa de
classes por baixo) nunca dispara (resolvido depois: a ROI limpa ao trocar a
camada ativa).

Verificação: o OGC entrou na main sem rebase (17b6859); a ROI rebaseada sem
conflito (9969276), com fmt, clippy, os testes de janus-app e janus-geo e o
autoteste da interface completo (release, 3 threads) `OK (42.7 s)`.

**Rótulos e camadas grandes (feito):** os rótulos de uma coluna (menu da camada
→ Labels, `--labels CAMPO[,TAMANHO]`), com tamanho, cor e halo. O de um polígono
fica no ponto interior, o de uma linha no meio do comprimento e o de um ponto à
direita. As feições maiores vêm primeiro, nenhum rótulo cobre outro (nem entre
camadas) e nenhum vai numa feição menor na tela que duas vezes a altura do
rótulo (1500 por vista no máximo). A coluna é lida numa thread (OGR sem
geometrias). Ficam no estilo (Copy style), no projeto e no PNG/animação. As
camadas grandes são lidas inteiras até 100 milhões de vértices (antes cortadas
em 20 milhões). Os níveis da GPU são feitos só onde ficam, um lote de pedaços
por vez, e um anel menor que a tolerância vira um ponto; enquanto são feitos, a
CPU desenha no máximo 300 mil vértices por quadro. O pick usa uma grade das
caixas: 38 µs em vez de 0,7 ms. Num CAR estadual sintético (1,2 milhão de
polígonos, 34 milhões de vértices; tools/bench_vector_draw.py,
bench/vector-draw.json), a camada aparece inteira em 3–4 s e 97% dos contornos
acendem com tudo à vista (antes 56%, de um arquivo cortado). Um quadro leva de 4
a 9 ms com tudo à vista e 0,4 ms de perto, com 4,9 GB de memória. Autoteste nos
estágios 270–274.

Faltou: menos memória (subir em partes, liberar as coordenadas `px` já
colocadas), busca de feição pelo texto do rótulo, a figura dos rótulos com zoom
(o `--view` nas capturas). **Depois** (1.14.0): menos memória (−43%) e a busca de
feição pelo rótulo.

Verificação dos rótulos: rebaseados sobre a ROI e o OGC (conflitos só em
project.rs, nos dois campos novos de VectorEntry, no usage.md e nos blocos do
autoteste; os dois lados mantidos), fmt e clippy limpos, os testes de janus-app
(79) e janus-geo passando, o autoteste da interface completo `OK (43.8 s)` com o
build do agente. O build release e o autoteste depois do rebase ficaram por
rodar: o trabalho foi encerrado a pedido do usuário. (O código saiu na 1.12.1.)

**Alertas oficiais (9542da1, na main, sobre a 1.12.1; sem versão).**
Validation → Official alerts... (aba Alerts) compara o mapa de datas de mudança
de uma rodada com o DETER (WFS do TerraBrasilis, Amazônia ou Cerrado, baixado
numa tarefa e aberto como camada), qualquer camada de polígonos datados, ou os
rasters GLAD-L, GLAD-S2, RADD e integrados (o GLAD dos GeoTIFFs públicos da UMD,
sem chave, por /vsicurl/; o RADD e os integrados dos tiles z14 públicos do GFW,
decodificados pelas cores, ou de arquivos), na grade do mapa, sobre a área comum
e uma janela de datas (janus_validation::alerts): área nos dois, só no mapa, só
nos alertas; as frações detectadas e confirmadas por área e por contagem, Dice;
o atraso (mediana, quantis, dentro de 30/90/365 dias, histograma); por classe ou
confiança; o mapa de concordância e as datas dos alertas como camadas; CSV;
`--alerts FONTE[,CHAVE=VALOR...]`. Testes no WFS de mentira e em rasters
GLAD/RADD sintéticos (números exatos), as fontes reais sobre Rondônia em
#[ignore]; autoteste 290-296 (ui_test_alerts.rs). Os rasters de alerta são
reprojetados com o transformador exato (gdalwarp -et 0: o aproximado é
interpolado por pedaço lido e, lido linha a linha, pegava o outro vizinho em 6
de 16 000 pixels do GLAD-S2 numa grade de 20 m). Contra geopandas, rasterio,
numpy e scipy (`tools/bench_alerts_vs_python.py`, bench/alerts-vs-python.json):
os mesmos números nos seis casos; polígonos sintéticos 0,54 s contra 1,84 s,
GLAD-S2 sintético 0,30 s contra 1,27 s; perto de Novo Progresso (o ano de
detecção do LandTrendr no NBR dos compostos 2017-2024, janela 2019-2023) DETER
0,03 s contra 0,11 s, GLAD-S2 0,21 s contra 0,28 s, GLAD-L 0,57 s contra 0,66 s,
RADD 0,14 s contra 0,20 s. Capturas `--shots alerts` (shots_alerts.rs) na seção
14 do guia de validação.

**Linhas de vetores com "brilhos" (2026-11-04, sem versão).** Nas camadas do
usuário (EU_Vector: contornos do GADM e do WDPA) apareciam pontos claros e
escuros onde a linha volta sobre si, onde vértices quase se tocam e ao longo de
segmentos menores que um pixel, mudando ao arrastar o mapa. Causa: cada
segmento era um quadrilátero próprio (pontas estendidas, borda suavizada, aro
escuro), misturado por cima dos vizinhos; o aro de um apagava o miolo do outro.
Agora as linhas de uma camada são a união das cápsulas dos segmentos: uma
primeira passada grava a distância de cada pixel ao segmento mais próximo como
profundidade, a segunda mistura a cor só onde ela é a menor, uma vez (stencil
com o número do desenho); cada desenho tem a sua faixa de profundidade, e o
posterior fica por cima. Teste `janus-gpu/tests/vector.rs` contra a mesma
união desenhada na CPU: antes 800-1560 pixels errados por quadro, agora nenhum
(no máximo 2 de 255) em larguras 1, 1,5 e 2 px e quatro deslocamentos de
fração de pixel. Custo, WDPA (41 158 polígonos, 34,6 milhões de vértices) sobre
uma série 2000 × 2000: o quadro inteiro de ~3,8 ms para ~6 ms; mais perto,
igual dentro do ruído.

**Zoom, calculadora, barras de título (2b3bf59, 45c5833; 2026-11-04).** Só com
vetores o mapa chega 8 vezes mais perto (VECTORS_ALONE_ZOOM: a precisão float32
dos pontos); o zoom máximo passou de 256 para 1024 pontos de tela por pixel da
camada mais fina (na série 214_067, 7318 × 7329 a 30 m, o usuário via o pixel
delimitado, mas pequeno). A calculadora abre com o editor vazio e o exemplo como
dica em itálico, que some na primeira tecla. As barras de título das janelas têm
3 pontos de margem em cima e embaixo (panels::window): ~26 pixels em vez de 43.

**Histórico em Python (2026-11-04, sem versão).** O "Copy Python" copiava
direto para a área de transferência, sem mostrar nada, e só as rodadas do Zeit
tinham script. Agora Tools → Python history... (e a paleta) lista toda rodada
terminada (estado "done" da proveniência; abrir, ver e fechar camadas não
entram, nem rodadas canceladas ou que falharam), a mais nova em cima, guardada
entre sessões (`history.jsonl` na pasta de dados do Janus, as últimas 5000;
history.rs). Cada entrada tem um cabeçalho (versão, ferramenta, hora, série,
escopo, pasta, arquivos) e o código: o `rerun.py` da rodada quando há um, ou a
rodada "como dados" (parâmetros, entradas, janela, saídas em valores Python, com
o comando equivalente quando existe). Scripts de verdade: as ferramentas do
Zeit (o rerun.py que já existia), Reproject, resample, clip (`gdal.Warp` com as
mesmas opções do gdalwarp, arquivo por arquivo) e Rasterize (as mesmas feições,
valores e grade por `gdal.RasterizeLayer`; texto vira classes numeradas pela
ordem dos nomes), em scripts.rs; escrevem na pasta `python` da rodada, e o
autoteste os roda (JANUS_GDAL_PYTHON, senão JANUS_PYTHON) e compara com os
arquivos do Janus: warp 8 arquivos iguais (192 000 valores), rasterize por
atributo e por classes iguais (24 000 cada). O editor ao lado colore a sintaxe e
é editável: Copy, Save .py..., Save notebook... (ipynb), Revert, Open folder,
Provenance, Remove; filtro; All as .py... (uma célula `# %%` por rodada), All as
notebook..., Clear history.... Os botões "Copy Python" viraram "Python..." e
abrem o mesmo editor sem entrar no histórico: o do gráfico (pino ou ROI; o
cursor saiu, ele muda ao mover o mouse), o da validação (zeit.accuracy, aba
Report) e o das transições; "Copy Python of the run" virou "Python of the
run...". No autoteste e nas capturas o histórico vai para um arquivo temporário.

**Mais scripts no histórico em Python (2026-11-04, sem versão).** Scripts de
verdade (scripts.rs) também para Polygonize (`rasterio.features.shapes` sobre os
códigos inteiros, simplificação do shapely com topologia, o sieve do Zeit só com
área mínima, área e perímetro geodésicos do pyproj, pixels e médias por
bincount; GeoPackage com as mesmas colunas), Zonal statistics (cada feição
queimada sozinha por `gdal.RasterizeLayer` na sua extensão, estatísticas em
float32 com somas sequenciais e o percentil linear do Janus, a área dos pixels
como a PixelAreas: nós a cada ≤129 × 129 com a área geodésica do OGR,
interpolada; os mesmos CSVs longo, largo e de transições), Regularize (lê a
série pelo `series_code`, mediana por nanmedian, medoide com a mesma soma banda
a banda e o primeiro argmin, a data mais limpa por uma classificação em tamanho
reduzido que pode diferir; preenchimento linear e um porte numpy do
`whittaker::smooth_into` com as mesmas operações na mesma ordem; os períodos
calculados no Rust), a calculadora quando não há estágios nem reduções no tempo
e todas as camadas estão na mesma grade (a tabela de entradas por data feita no
Rust com `match_date`, a expressão por `calc::python::numpy`) e Build series
(`gdal.BuildVRT` com a mesma grade, descrições e comprimentos de onda; COG por
`gdal.Translate`). O autoteste (ui_test_scripts.rs) escolhe o Python pelos
imports do script (JANUS_GDAL_PYTHON, JANUS_PYTHON, `python`) e compara rasters,
GeoPackages (feições pela posição, campos como texto ou número) e CSVs (célula a
célula, tolerando a última casa escrita): regularize 4 arquivos iguais,
polygonize 5 feições (4 com o sieve), zonal 3 CSVs (369, 210 e 54 células),
build 8 VRTs, calculadora 16 datas × 60 000 valores com diferença máxima 0.

**Alertas com mapas do disco; "years" é duração (2026-11-04, sem versão).** A
aba Alerts lista, além dos mapas de datas das rodadas, os mapas únicos abertos
como camada do disco e um arquivo escolhido em *File...*; suas datas (banda 1, 0
ou sem dado: sem mudança) são lidas como anos decimais, ano e dia (2019183),
YYYYMMDD ou dias desde 1970, escolhidos em *Its dates as* ou detectados pelo
maior valor (`alerts::DateCode`, `read_change_map_as`: lidos em f64, porque
YYYYMMDD passa dos inteiros exatos do float). Sem camada de rodada por baixo, o
mapa de concordância abre como camada própria. `--alerts ...,mapfile=,dates=`.
Autoteste 296-297: o mapa da rodada regravado em YYYYMMDD (Int32) dá os mesmos
números contra o GLAD-S2. A unidade "years" (uma duração: a do LandTrendr, anos
até a recuperação) deixou de ser tratada como data: Areas conta por anos
inteiros ("2-3 years", coluna "length"), Polygonize não põe coluna de data, a
validação a trata como intervalos, Pixel values mostra "2.5 years", Zonal a
trata como valores. Pixel values mostra um ano decimal como a data
(2019-07-02), não arredondado ao ano.

**ROI e perfis em shapefile (2026-11-04, sem versão).** *Save ROI as vector...*
grava também `.shp` (texto em UTF-8; `polygon_file::vector_driver` escolhe o
driver pela extensão e apaga os arquivos irmãos antes). *Profiles of every
line...* ganhou "Points": as amostras como pontos no CRS da série, em
GeoPackage (numa transação) ou shapefile (nomes cortados a 10 letras pelo GDAL,
no máximo 255 colunas), as linhas da tabela larga: `fid_line`, campos, `part`,
`sample`, distância, `col`, `row` e uma coluna por data
(`Profiles::write_points`). Testes: o polígono relido do shapefile dá os
mesmos pixels (os anéis voltam girados); no autoteste a ROI em shapefile dá os
mesmos 3609 pixels e os 502 pontos dos perfis batem com a tabela larga.

**Capturas com `--roi` e `--layer` (2026-11-04, sem versão).** A captura com
`--roi` e duas camadas (mapbiomas_grid com `--layer landsat`) nunca disparava: a
ROI era posta quando a primeira camada abria, a de `--layer` virava ativa e
`set_active` limpava a ROI (ela é da grade anterior), e a captura esperava para
sempre a série da ROI. Agora a ROI da linha de comando é posta de novo, na grade
da camada ativa, quando as camadas de `--layer` terminam de abrir (5 s no
guia). `--view` disparava (com e sem aspas no PowerShell 5.1); `--view` e
`--roi` agora aceitam também os números como argumentos separados (`--view 30 20
4`, como um PowerShell que passe o array partido), em vez de abrir "20" e "4"
como arquivos. Uma captura que espera mais de 30 s diz o que falta
(`--screenshot: 30 s waiting for the ROI's series`), a cada 30 s.

**Busca de feição pelo rótulo (2026-11-04, sem versão).** A paleta de comandos
lista, entre os comandos, as feições das camadas vetoriais com rótulos cujo
rótulo contém o texto digitado (sem caixa; o rótulo inteiro primeiro, depois o
começo, depois uma palavra; até 50): *Go to feature: ...* leva o mapa a ela e a
marca na tabela de atributos (aberta, sem filtro). A busca é feita uma vez por
texto (a paleta redesenha a cada quadro e uma camada pode ter um milhão de
rótulos), e as feições não entram nos comandos recentes. Autoteste 272: "riv"
acha River, "FIELD" acha Big field, e ir até ela move o mapa e a marca.

**Menos memória nas camadas vetoriais grandes (2026-11-04, sem versão).** No CAR
sintético (1,2 milhão de polígonos, 34 milhões de vértices; `--measure-vectors`,
3 núcleos) a camada desenhada ocupava +4865 MB; a conta não fechava: dados 852,
colocação ~1080, GPU 730 (o relatório do alocador do wgpu, agora impresso pelo
`--measure-vectors`: 1007 MB alocados depois do upload, 1738 durante, com o
staging). O resto (~2,2 GB) era memória liberada que o mimalloc (v3) guarda na
thread que a liberou: as threads do rayon e a thread do build, que termina e
deixa as páginas abandonadas, só as devolvem quando voltam a alocar.
`vectors::give_back()` (`mi_collect(true)` em cada thread do pool e na que
chama; `libmimalloc-sys` com `extended`) depois da leitura, da colocação, do
build para a GPU e do upload: +2765 MB desenhada (−43%), pico 5882 MB em vez de
6633; quadros e pick iguais (7–11 ms com tudo à vista, 2 ms 8× mais perto, 0,6
ms de perto). Restam os dados (f64) e as coordenadas colocadas (`px`).

**WFS: as capabilities do diálogo dadas ao driver (feito).** O driver WFS do
GDAL pedia de novo o GetCapabilities que o diálogo acabara de ler (11,5 MB e
10 186 camadas no IBGE) para listar os campos e para baixar. Agora
`Capabilities::raw` guarda o documento, `FeatureRequest::capabilities` o leva e
o driver abre um arquivo `<OGRWFSDataSource>` (a URL e o WFS_Capabilities, na
pasta temporária) sem pedi-lo: 3,7 s → 1,4 s os 2 municípios do IBGE
(`ogc_network`), os campos idem; fora da chave do cache. Teste no servidor
local: os mesmos campos e as 1500 feições sem nenhum GetCapabilities.

**WMTS ao vivo (feito).** Teste de rede contra o GIBS da NASA (Web Mercator,
1332 camadas, 5,7 MB em 8,8 s): o relevo BlueMarble sobre a caixa UTM, 5 tiles
em 0,5 s. Achou dois defeitos: 123 camadas de vector tiles (`.mvt`) recebiam
um modelo de tile que nunca desenharia, e 23 ficavam com `{Time}` na URL (o
GIBS lista primeiro um modelo com um `{Time}` que a camada não declara e depois
um com o valor escrito). Agora vale o primeiro modelo de imagem sem nada por
preencher, os formatos listados são só imagens (sem imagem, sem tiles) e o
GetTile por KVP leva as dimensões (`&Time=...`): 1209 camadas desenháveis, 0
modelos por preencher. Teste unitário com os três casos.

**Projeto com camadas web reaberto; GetFeatureInfo (feito).** O autoteste só
checava as entradas do projeto; agora o estágio 289 salva o projeto, apaga o
GeoPackage da OGC API e o abre de novo: a mesma série, a camada WFS lida do
arquivo (nenhum GetFeature), a da OGC API baixada de novo (5, *first 5*), o
mapa WMS com o tempo fixo e seus tiles pedidos com TIME=2020-01-01.
GetFeatureInfo: um clique no mapa pergunta aos mapas WMS visíveis cuja camada é
`queryable` o que há ali (`ogc::feature_info`: imagem de 101 px em Web Mercator
na escala do mapa, o ponto no meio, I/J ou X/Y conforme a versão, o TIME do
mapa; GeoJSON, senão texto (GeoServer e MapServer), senão HTML; GML não). A
janela *Map info* lista cada mapa com as feições e os campos; o formato e a URL
ficam no projeto. O servidor local responde GetFeatureInfo (o quadrado sob o
ponto); autoteste 288: um clique sobre o primeiro quadrado traz "plot 1" no
tempo do mapa. Ao vivo no DETER (TerraBrasilis): um alerta de 2023 em Novo
Progresso, com classe, dia, satélite, município e área, em 2,1 s (GeoJSON) e
1,7 s (texto).

**Cache de resolução total por blocos nos stacks pixel-interleaved (2026-11-04,
sem versão).** Medido primeiro: paginar datas com zoom já não era lento desde
eb70f9d (as páginas por lugar; no tour, cada data a ~20 ms, 3 quadros, o piso
do tour). O caminho patológico que restava era o cache de resolução total
(*every series*, série num HDD ou *Build now*): construído data a data, cada
data descomprimia o arquivo inteiro (no CCDC, 125 datas × 7 bandas Float64, 4
threads: a primeira data só depois de 253 s, ~2,2 h no total, 4 núcleos
ocupados o tempo todo). Agora `FullResCache::submit_by_blocks`: todas as datas
que faltam de uma vez, bloco a bloco (`BlockSampling` em resolução total, cada
bloco descomprimido uma vez), os pixels de cada data nas faixas de 64 linhas do
cache e cada faixa completa gravada data a data; grupos de datas no que cabe em
um oitavo da memória. No CCDC: 125 datas em 6,7–7,2 s, 313 MB, os tiles de cada
data lidos do cache em 2,5 ms; idênticos ao GDAL bit a bit (3 datas, 300 × 300).
Tour com `--full-res all` (opção nova, só nesta execução): zoom 2,8 → 0,43 s,
cada passo do pan em lugar novo 0,7 s → 20 ms, ROI 512² 1,9 → 0,28 s, total
22,6 → 11,5 s, pico 6,1 → 5,5 GB. O tour imprime o tempo de cada passo do pan e
de cada data; `--measure-cache` respeita `--threads`;
`examples/fullres_build_bench.rs`. Teste: `tests/interleaved.rs` compara o cache
(construído por blocos e relido do arquivo) com o GDAL bit a bit, em tiles
Float64, em faixas Int16 de 7 linhas e com NDI + QA. No modo padrão (HDD) num
SSD o cache continua não sendo construído; construí-lo também para esses
arquivos (313 MB, ~7 s na primeira abertura) fica como ideia.

**O que ficou para trás:**
- Alertas: o tour de validação precisa do MapBiomas, que respondeu 403 em
  2026-11-04 (o make_tutorial_data.py segue sem ele).
- Rótulos e camadas grandes: o build release e o autoteste depois do rebase (o
  do agente, antes do rebase, deu OK); ainda menos memória nas camadas grandes
  (liberar as coordenadas `px`, ~0,9 GB no CAR sintético; as do arquivo em
  f64, 0,85 GB);
  a figura dos rótulos com zoom.
  (O build já saiu nas releases, e a memória caiu 43% na 1.14.0.)
- ~~Um crash raro nos testes de janus-geo~~ **Resolvido (f44f4d0, 1.12.1):**
  quatro lugares registravam os drivers do GDAL cada um por si, e dois
  GDALAllRegister ao mesmo tempo corrompiam o heap; derrubou a CI da 1.12.0
  (Linux e Windows), que nunca foi publicada. Agora só `vectors::register()`.
- OGC: o tempo de um WMTS (hoje o Default do servidor; a data da série como no
  WMS), zoom para a extensão de um mapa, a auditoria de layout do
  diálogo novo.
- ROI e perfis: o tempo no build release sobre os dados do guia.
- Publicado como 1.12.1 (a tag v1.12.0 falhou na CI e ficou sem release); os
  alertas oficiais, as linhas sem brilhos, o zoom (vetores e 1024), a dica da
  calculadora, as barras de título finas e o histórico em Python saem na 1.13.0
  (publicada só para Windows e Linux: o runner de macOS não veio).
- 1.14.0: o histórico em Python com scripts reais para polygonize, zonal,
  regularize, calculadora e build da série; alertas contra mapas de datas do
  disco; ROI e perfis em shapefile; busca de feições pelo rótulo; menos memória
  nas camadas grandes; WFS com as capabilities do diálogo, WMTS ao vivo,
  GetFeatureInfo e o projeto com camadas web reaberto; o cache de resolução
  total por blocos nos stacks pixel-interleaved; release sem esperar o macOS.
- 1.15.0: Janus e Zeit (3.0.0) sob GPL-3.0-or-later. O que vinha de código
  GPL-2-only foi reescrito em sala limpa: o lasso do CCDC (GLMnet), a
  fenologia (phenofit), a suavização bayesiana (sits), os pesos de QA, e o
  TempCNN e o L-TAE do janus-ml (do sits; agora dos autores, Pelletier 2019 e
  Garnot & Landrieu 2020). Modelos TempCNN/L-TAE de versões anteriores pedem
  novo treino. Falta resolver: LandTrendr (sem licença publicada) e as
  licenças de CODED, EWMACD, twdtw e snic.c (conferidas em 2026-11-16; só a do EWMACD não foi
  encontrada). Publicado como 1.15.1: a tag
  v1.15.0 falhou na CI (cargo fmt e clippy dos arquivos novos do janus-ml).
- 1.15.2: as capturas do guia de deep learning refeitas com as redes novas
  (`--shots ml`, a pilha Landsat de Rondônia 1690 x 1675 e o MapBiomas 2022 em
  E:\janus-guide); o texto do U-TAE com a rodada nova (95,7%, 50 min).
- 1.16.0: as ferramentas do TSA do FORCE, pelo zeit-core (3cb0f1b, no Zeit 3.1.0):
  Interpolar (grade regular), Métricas temporais, Fold por período, Padronizar,
  Tendência linear de um fold, CAT, Observações de céu claro e Fenologia polar,
  iguais às do Zeit a 1e-5. Saídas cujas bandas a ferramenta decide e o parâmetro
  de múltipla escolha. O teste dos alertas que falhava no Ubuntu (duas funções
  apagavam a mesma pasta) corrigido.
- 1.17.0 (271b45c): Tasseled Cap (FORCE) e Ajuste espectral (FORCE), pelo zeit-core
  (Zeit 3.1.0), em pixel e raster. Iguais ao Zeit bit a bit em fixtures que misturam datas
  Landsat 5/7/8/9, MODIS e Sentinel-2 (`tests/l2.rs`, `tools/l2_fixtures.py`). O sensor de cada
  data vem do STAC ou do nome do arquivo (`janus_zeit::sensors`), e uma data sem sensor é um erro
  que a nomeia. O Copy Python foi conferido no Zeit (88.036 valores, no máximo 5e-9); o bug do
  WIP, o Copy Python chamar as bandas SWIR de swir1/swir2 onde o Zeit procura swir16/swir22,
  está corrigido (passa `bands=`). São as primeiras peças da futura janela *Analysis-ready data
  (Level 2)*, a fase depois da 56 (ver o primeiro parágrafo da seção da fase 56).
- 1.17.0 (NBAR-a): NBAR (c-factor) (`nbar`, Data preparation), pelo `zeit.nbar`
  (Roy et al. 2016, 2017): as bandas por papel (qualquer subconjunto dos 11 do Zeit) e as quatro
  bandas de ângulo da série (`sza`, `saa`, `vza`, `vaa`, em graus ou em centésimos de grau), uma série
  por banda e, se pedido, uma por c-factor. O SZA normalizado "scene" (a média do SZA observado de cada
  data nos pixels válidos da janela) é feito por uma primeira passada de `run_job` sobre os ângulos,
  faixa a faixa, antes das faixas de cálculo (`nbar::scene_means`); no gráfico vale o SZA do próprio
  pixel. Iguais ao Zeit a 1e-6 (`tests/nbar.rs`, `tools/nbar_fixtures.py`); o script do raster rodado
  no Zeit dá os mesmos valores da execução (`janus-app`, `python::tests`). Os papéis opcionais do
  manifesto (`optional_bands`) servem para "qualquer subconjunto"; "ao menos uma" é erro em tempo de
  execução. Fora do `--selftest-zeit` (a série de teste não tem bandas de ângulo).
- 1.17.0 (NBAR-b): os ângulos do Sentinel-2 vêm do MTD_TL.xml de cada data
  (`angles = "sentinel2"`, `view_band` B06 como o HLS), pelo port do `zeit.sentinel2_angles`
  (`s2angles.rs`: grades de 5 km, detectores fundidos, bilinear sobre os cantos válidos, azimutes por
  seno e cosseno, outro CRS pelo OSR, vários tiles por data; quick-xml, sem GDAL no parsing). Iguais ao
  Zeit a 4e-5 grau (zenites) e 6e-5 (azimutes) em 600 mil valores de 23LKC (`tests/s2angles.rs`,
  `tools/s2angles_fixtures.py`), e o NBAR da série a 1,2e-7 (`tests/nbar_s2.rs`). Os hrefs dos itens
  STAC (`granule_metadata` / `granule-metadata`) ficam no VRT de cada data (`STAC_GRANULE_METADATA`,
  `stac_vrt`), os locais saem do .SAFE ou de um MTD_TL.xml ao lado (`granules::of_series`, no app
  como `sensors_for`); os papéis de ângulo deixaram de ser obrigatórios (só o modo `bands` os exige,
  em tempo de execução). Os ângulos são calculados por faixa (duas vezes, com SZA "scene": uma na
  primeira passada). Falta: ler o Earth Search de verdade (o href do `granule_metadata` não foi
  conferido na rede) e o `view_band="each"`.
- 1.17.0 (J4): ImproPhe (FORCE) (`improphe`, Data preparation, só raster), pelo
  `zeit.improphe` (zeit-core f20ff43): a série ativa é a fina (todas as bandas de cada data menos a de
  qualidade, que mascara as datas) e a grossa é **outra série aberta**, escolhida num parâmetro novo do
  manifesto, `"type": "series"` (valor `{name, inputs}`, o app resolve para o `CubeInfo` da camada e
  escreve um VRT por banda em `JobSpec.other: OtherSeries`, que não passa por `bands` porque o `Inputs`
  exige o T e o tamanho da série ativa; no MCP é o argumento `coarse` do `run_tool`). A grossa vai à grade
  da fina por vizinho mais próximo (o pixel em que o centro cai, o que o GDAL e o `reproject_match` fazem;
  mesmo CRS obrigatório, senão recusa) só na janela, e o `run_job` segura a janela inteira (a PCA é global e
  o círculo passa de qualquer faixa): `prepare_fine` por ano (CF) ou uma vez (L2), `predict` por camada, com
  teto de 6 GB e mensagem. A saída tem uma banda por camada e banda da grossa, com as datas dela (`bands:
  true`). Igual ao Zeit (203.882 valores, 10 casos: CF com 3 anos e 2 campos, L2 com 4 cenas, force e pca nas
  quatro combinações, estação que cruza o ano, janelas) em todos os bits, e o Copy Python rodado no Zeit
  igual ao do `run_job` (2.462 valores). O estimador é analítico (pixels x área do círculo x camadas, medido
  com 300 x 300 px e três raios, dentro de 25%). Falta: um tile a tempo (a janela inteira em memória limita
  a uns 1 500 x 1 500 px com 100 datas de 6 bandas), o `resmerge` do Sentinel-2 de 20 m para 10 m e a série grossa ser lida só
  na janela no Copy Python. (O `resmerge` veio na 1.18.0, dentro do Level 1C para reflectância.)
- 1.17.0 também: a janela Time series analysis (fase 56, menos as capturas e a página do site, feitas
  na 1.37.0); o site
  novo (a história Explorar, Detectar, Provar, o demo no navegador, o catálogo de métodos, as trilhas de
  guias, busca, vídeos curtos, docs e News); os scripts do histórico de Python com o Zeit (load_raster e
  save_raster: warp 50 -> 18 linhas, zonal 320 -> 100, regularize 238 -> 32) e o Copy Python da
  validação (69 -> 27 linhas).
- 1.17.1: o Copy Python, o rerun.py e os scripts do histórico com o Zeit 3.2 e 3.2.1 (zonal_stats,
  rasterize, polygonize, build_vrt, load_raster com pixel=, window=, bands=, scale=, qa=, qa_to_fmask):
  o pino de LandTrendr do guia em 4 linhas de código (eram 118), CCDC 30 -> 11, zonal 100 -> 17,
  montagem de série sem osgeo; os exemplos Python do site gerados pelo pixel_script e rodados com os
  números dos guias. Corrigidos no caminho: uma pilha multibanda lia as bandas da primeira data em todas,
  NDFI/tmask/CODED sem máscara, o CCDC com NaN, a escala da calculadora com bandas de escalas diferentes.
- 1.17.2: a 1.17.1 publicada (a tag dela falhou no teste do Linux, que dependia de onde o script quebra a
  linha, e o release não saiu), com os clipes do site e o passo do macOS montando o .dmg num diretório fixo.
- 1.18.0: a tela de interpretação da validação no estilo do Validation Viewer (Dr. Matthias Baumann, HU
  Berlin): painel em cartões, arranjo próprio, cartões grandes com pixel, subgrade e ponto, combos
  RGB/CIR/SWIR, imagens Esri Wayback por ano com lightbox, pré-busca, cache e modo offline, um rótulo por
  ano e fração de cobertura (o Google Earth histórico ficou de fora pelos termos de uso). Também: Level 1C
  para reflectância de superfície (FORCE) como ferramenta, o plugin JPEG 2000 do GDAL nos pacotes, os
  embeddings compactos (int8) do Zeit, e o crash do mimalloc com memória entregue ao GDAL.
- 1.19.0: a janela Analysis-ready data (FORCE Level 2, fase 57): NBAR, ajuste espectral para o
  Sentinel-2A, Tasseled Cap e ImproPhe numa cadeia, a série multibanda harmonizada entre as etapas,
  To look at, prévia da cadeia na ROI com a cortina contra a série de entrada, Use in Time series
  analysis, proveniência e Run again; o Copy Python da cadeia pelo pixel_script (os passos depois do
  NBAR ou do ajuste leem a série harmonizada), conferido no Zeit (158 bandas, 8,4e-7); o executor
  das etapas (chain.rs) compartilhado com a janela do TSA; autoteste 310-319.
- 1.19.1: a calculadora ganha corr(x, y, lag=, method=) (Pearson ou Spearman, y à frente) e a
  unidade m (meses) nas durações (lag(x, 1m), mean(x, 3m)); a ferramenta de fenologia não diz mais
  que é um port do phenofit (escrita a partir dos artigos), e o guia de fenologia refeito (27 estações).
  As ferramentas EOF e correlação defasada (Zeit 3.8.0) entraram na 1.21.0.
- 1.19.2: o contorno de um polígono desenhado pela CPU (a feição sob o cursor, o ROI, o polígono em
  edição) como linha aberta que começa no meio da primeira aresta (ring_line): a linha fechada do egui
  junta todo canto em ponta, e de longe um anel pequeno reduzido a poucos pontos volta sobre si e
  joga as pontas pelo mapa (as feições do WDPA, de milhares de anéis, pareciam brilhar sob o cursor).
  As actions dos workflows nas versões de Node 24.
- 1.20.0 (fases 58-62): relatório de falha (gancho de panic, minidump no Windows, aviso na abertura
  seguinte só depois de uma falha, nada enviado sozinho); Help → Welcome com dados de exemplo
  (release sample-data-v1), o "?" de cada ferramenta e o padrão no hover dos parâmetros (nada abre
  sozinho no início, a pedido do usuário); Save figure (PNG/SVG em mm e dpi) do gráfico, do
  Analysis e do transecto, e grade, seta do norte e título no PNG do mapa; o eixo Y da direita, as
  barras e o deslocamento pela defasagem do corr; File → Climate data (CHIRPS v3; ERA5 fora);
  Tune on samples (busca por hipercubo latino nos pontos de calibração, Pareto, PRCC, k-fold,
  tune_tool no MCP, o Python da busca). Também: os pins sem o cursor quando o mouse sai do mapa,
  o aviso de nova versão em destaque, e o polar phenology diz por que não roda numa série que não
  é regular (antes só "error").
- 1.21.0 (fase 63, item 4 do ENVI): Temporal dynamics → Temporal EOF (modos das anomalias como
  mapas, componentes principais, variância explicada, teste de North com as datas efetivas,
  varimax; exato até 1000 datas, aleatorizado acima) e Lagged correlation (cada pixel contra uma
  série motora em outra grade e CRS, a média da janela ou um CSV; r, melhor defasagem, p com o n
  efetivo, Sidak e FDR); a aba Analysis → Modes (scree, componentes, r por defasagem, histograma,
  Show map, Save figure); o modo da EOF desenhado sobre as anomalias do pixel; Copy Python por
  zeit.eof e zeit.lagged_correlation (Zeit 3.8.0); o guia eof.html (EVI do oeste da França ×
  CHIRPS v3) e o corr() na página da calculadora; autoteste 320-327. A tag ficou sem binários (o
  clippy 1.100 do CI reprovou um laço do autoteste).
- 1.21.1: toda janela pode sair da principal para uma janela própria do sistema (outra tela), a
  pedido do usuário: Detach / Back to main window no alto do conteúdo, fechar a janela do sistema a
  traz de volta; panels::window e panels::modal (31 janelas e 7 diálogos, a calculadora inclusive);
  os prompts curtos (Go to, Changes not saved) ficam na principal; autoteste 385-392. A correção do
  clippy da 1.21.0.
- 1.22.0: a parte 3 do levantamento do ENVI, em boa parte: MNF, CVA, iMAD e a normalização
  radiométrica (Zeit 3.9), o teste omnibus de mudança do Sentinel-1 (envi.html, autoteste
  400-409); em Tools > Data preparation, a correção topográfica (o sol de cada data, o Copernicus
  DEM, autoteste 370-374) e o co-registro das datas pelo AROSICS (global e por pontos de amarração,
  referência data, mediana ou outra camada, autoteste 375-379), com o guia data-preparation.html.
  Faltam a detecção de nuvens sem QA (Fmask, OmniCloudMask) e a fusão STARFM no app (o Fmask do
  Sentinel-2 L1C está no `level2`; o resto segue em aberto); os menus por
  hover, a geometria das janelas destacadas, a coluna do CSV e a exportação de figuras "como na
  tela" ficaram nos worktrees janus-ui e janus-fig, sem merge (entraram na 1.23.0). A tag ficou sem binários (o
  --selftest-zeit do CI rodou a correção topográfica numa série sintética, sem o sol das datas).
- 1.22.1: o --selftest-zeit deixa de fora a correção topográfica (o sol vem dos metadados das
  cenas e o DEM é baixado) e a normalização radiométrica (as datas sintéticas não têm pixels
  invariantes), e aceita as saídas que o MNF, o CVA, o iMAD e o omnibus decidem pelos dados (cada
  uma declarada no manifesto); os binários da 1.22.0.
- 1.23.0: o Save figure "como na tela" por padrão (o painel no tamanho em que está, desenhado pela
  GPU em 1x a 4x, o SVG das mesmas formas; o visual de publicação em mm continua como opção;
  autoteste 341-342, o PNG 1x contra uma captura real); os menus da barra trocam por hover quando um
  está aberto (autoteste 410-412); as janelas destacadas lembram posição e tamanho entre execuções
  (janus-rs.ini, pelo título; nenhuma abre destacada no início; autoteste 413-419); o CSV do driver
  da correlação defasada escolhe a coluna (y_column; o padrão pula year e filled, e o pcs.csv da EOF
  dava a coluna year).
- 1.23.1: os links abrem o navegador (no app em Rust nunca abriram: o eframe sem a feature "links",
  o open_url só escrevia "Cannot open url" no log); o Download da janela de atualizações no macOS e
  no Linux (e no Windows fora do instalador), Releases page, a página da release, os "?" dos guias,
  os links do About e a issue do aviso de crash. As versões anteriores não abrem o pacote novo pela
  janela de atualizações: baixar uma vez pela página de releases. Duas execuções da mesma ferramenta
  sobre a mesma entrada no mesmo segundo não dividem mais a pasta de resultados (a segunda ganha -2,
  -3...): no runner Linux o co-registro local do autoteste 378 começava no segundo do global e lia o
  shifts.csv dele.
- 1.24.0: Tab abre e fecha as datas (bandas) da série ativa em Layers e as setas para cima e para
  baixo mostram a data (banda) vizinha no mapa (autoteste 420). Um arquivo de bandas sem nome e de
  variáveis diferentes não some mais do mapa: a primeira banda lida, de poucos valores inteiros,
  fazia a série inteira virar classes, e as outras bandas saíam transparentes. O que se digita no
  range de cores vale no Enter (valia a cada tecla, e o texto era reescrito no meio). Ficou para
  depois: o valor digitado preso ao mínimo e ao máximo do raster.
- 1.25.0: File > Build VRT... junta uma pasta de rasters, ou alguns escolhidos, num só .vrt: mosaico ou
  uma banda por arquivo (`janus_zeit::vrt_file`, `vrt_ui.rs`; também no menu do painel Files; autoteste
  253-255). O basemap de satélite não fica mais com partes borradas ou vazias depois de muito zoom e
  arrasto: os tiles à vista não são mais descartados, e os que falharam são pedidos de novo sozinhos
  (`janus-geo/tests/basemap_zoom.rs`, à mão).
- 1.26.0: o mapa em CRS de um vetor (Layers > menu do vetor > Use this layer's CRS for the map, como o
  CRS do projeto num SIG): um canvas vazio no CRS da camada vira a camada ativa e as séries ficam
  abertas, reprojetadas; o que age sobre a série ativa (pinos, ROI, transecto, ferramentas, Display,
  exportações de valores) fica desligado com o motivo e o caminho de volta, que devolve pinos, ROI e
  transecto (`canvas_layer.rs`, autoteste 127-129). Vetores longe da série (fora da área de uso do CRS
  dela) são alcançados: a extensão do mapa inclui os vetores, e Zoom to it chega lá. Clique direito numa
  feição: Show in attribute table, Zoom to feature, Use as ROI / Follow as transect (autoteste 121).
  Só vetores: sem contorno de pixel nem pinos. As teclas do mapa (Tab, setas) não param mais com um
  widget que não é campo de texto focado (autoteste 420). Ficou para depois: com o mapa no CRS de um
  vetor, as janelas de ferramentas ficam escondidas e uma tarefa em andamento nelas só entrega o
  resultado na volta.
- 1.27.0: quatro ferramentas de visualizador. A régua (`U` ou View > Measure distance and area;
  `ruler.rs`, `janus-geo/src/measure.rs`): cliques são vértices e o arrasto ainda move o mapa, a
  distância aparece ao lado de cada vértice e, de três em diante, o polígono é preenchido com área e
  perímetro; geodésica no elipsoide WGS 84 (geographiclib) onde há georreferência, em pixels onde não
  há; funciona no mapa em CRS de um vetor e só com vetores; `T` e `R` a desligam e ela os desliga
  (autoteste 421). Propriedades da camada (Properties... no menu da camada e Layers > Layer properties
  na paleta; `properties.rs`): Summary (arquivo, driver, tamanho em disco, grade, CRS com código,
  unidades e área de uso, extensão, bandas, armazenamento, metadados, subdatasets; num vetor,
  geometria, feições e campos) e o texto do gdalinfo / ogrinfo, lidos numa thread sem estatísticas
  (autoteste 422). Modos de stretch no Display (`display.rs` `Stretch`, `panels.rs`): Auto,
  percentis, mín-máx e média ± kσ por camada, guardados no estilo, e Visible area, que fixa o range
  pelos pixels à vista (autoteste 423). Copy coordinate (`coord_menu.rs`, `janus-geo/src/coords.rs`,
  `status.rs`, `settings.rs`, `navigation.rs`): o clique direito copia o ponto em graus decimais,
  DMS, UTM, MGRS, CRS da camada e pixel; a barra de status escolhe o formato (Settings > Interface >
  Coordinates); o Go to lê MGRS e UTM com letra de banda (autoteste 424). Ficou para depois: Visible
  area só vale na série ativa, não nos mapas que uma execução gerou; UTM e MGRS não têm UPS perto dos
  polos (nada além de 84 N e 80 S); uma letra de banda S colada de outra ferramenta é lida como
  hemisfério sul.
- 1.28.0: as setas para cima e para baixo andam pela lista do Layers como ela é desenhada (a camada
  de cima ou de baixo selecionada, e ativa se for série, como um clique na linha); com a série ativa
  desdobrada (Tab), passam pelas datas dela antes de seguir (`contents.rs` `step_list`, autoteste 420).
  File > Open recent (`recent.rs`): os dez últimos arquivos, pastas, URLs e vetores abertos, em caminho
  absoluto, guardados no janus-rs.ini (`RecentFile=`); o que as ferramentas abrem passa por
  `open_output` e fica de fora (autoteste 425-427). Estilo de vetor por coluna (`vector_style.rs` em
  janus-geo e janus-app, Layers > menu do vetor > Style...): categorizado ou graduado (intervalos
  iguais ou quantis), legenda sob a linha no Layers e no PNG exportado, guardado no estilo, no projeto
  e no desfazer; as cores postas por ferramentas continuam valendo (autoteste 428). Seleção por
  expressão na tabela de atributos (`janus-geo/src/attr_expr.rs`, `vector_select.rs`): sintaxe do
  WHERE do SQL com lógica de três valores para os nulos, Select / Add / Clear, Ctrl+clique, Selected
  only, Zoom to selection e Export selected, as feições em amarelo no mapa (autoteste 429). Ficou para
  depois: a seleção não vai para o projeto nem para o desfazer; os atributos são texto (datas comparam
  como texto); dois testes de unidade (`figure`, `histogram`) caem só em debug num `debug_assert` do
  epaint (TexturesDelta descartado), em release passam.
- 1.29.0: um arquivo de várias bandas sem datas nem nomes cujas bandas têm escalas muito diferentes
  (uma pilha de métricas: 0-100, 0-0,4, anos 2001-2025) abre como pilha de variáveis, um stretch por
  banda (`display.rs` `bands_need_own_ranges`, `app.rs` `check_band_scales`): com o overview lido,
  pelo menos metade das bandas com largura 2-98 % abaixo de um décimo da do range comum e a mais larga
  50 vezes a mais estreita; a escolha em Layer info ou no projeto vale sempre. O menu Labels de um
  vetor escolhe a coluna num submenu (o ComboBox fechava o menu) e não fecha a cada clique dentro.
  Style... ganhou Fill polygons com opacidade (`vector_style.rs`, `vector_gpu.rs`), guardado no texto
  do estilo (`vfill=`), no projeto e no desfazer (autoteste 428); os furos agora saem por contenção
  (par-ímpar), não pela orientação dos anéis. Ficou para depois: uma série sem datas cuja minoria de
  bandas tem outra escala continua série (caixa à mão); sem GPU, e enquanto a GPU monta a camada, os
  polígonos saem só com contorno.
- 1.29.1: o preenchimento dos polígonos é triangulado pelo lyon (`lyon_tessellation`, par-ímpar) no
  lugar do earcut, cuja ligação dos furos crescia com o quadrado do número deles: no Ecoregions2017
  (847 feições, 15 milhões de vértices, uma com 22.220 anéis) o fill levava ~85 s e agora ~2 s além
  dos contornos. Os pontos onde anéis se cruzam entram como pontos extras da peça, depois das linhas,
  e `runs()` só junta intervalos contíguos (senão saíam retas atravessando o mapa). Style... mostra
  "Filling the polygons..." enquanto o fill é montado. O botão Update baixa e já instala (o Janus
  fecha, salva a sessão e abre de novo), sem o clique em Install now.
- 1.29.2: o estilo Categorized dá classe e cor a cada valor distinto da coluna (a paleta de 32 cores
  se repete), sem a classe Other cinza depois dos 63 primeiros: o BR_Municipios_2021 por CD_MUN só
  coloria Rondônia e parte do Acre. Só as listas têm limite (`MAX_LISTED`, 63): a janela Style
  lista as 63 primeiras classes e a sem valor, `rows(limit)` monta só essas linhas a cada quadro, e
  a legenda em Layers e a do mapa exportado continuam curtas.
- 1.29.3: os pixels ficam no lugar com zoom: o overview e os tiles de detalhe por cima (e as imagens
  de um composto RGB, os tiles provisórios grossos de um basemap ou de uma camada web sob os finos)
  são uma pilha desenhada de cima para baixo, cada imagem marcando no bit alto do stencil os lugares
  que cobre (`MapFrame::begin_stack`/`end_stack`, `fs_mark`); o NoData (descartado no shader) ou
  transparente de um tile não mostra mais a imagem grossa de outra grade embaixo, que fazia dentes
  em toda borda dos dados (um arquivo de 21 bandas tem overview com fator ~1,6). Vale reto ou
  reprojetado, no mapa, nas outras camadas, nos painéis e nos compostos; uma camada translúcida ou
  com mescla é misturada uma vez em todo lugar, e as reprojetadas translúcidas ganham detalhe. As
  linhas vetoriais ficam com os 7 bits baixos do stencil.
- 1.29.4: rasters de 8 bits ocupam metade da memória de GPU: uma série Byte ou Int8 sem scale, offset
  nem valores calculados das bandas (diferença normalizada, expressão, embeddings compactos) vai para
  a GPU em floats de 16 bits, o overview e os tiles de detalhe (`R16Float`: todo inteiro até 2048 e o
  NaN são exatos; overview e tiles são lidos por vizinho mais próximo), conferido na primeira data
  enviada (`janus_session::values_are_raw_bytes`, `janus_gpu::fits_half`); uma data depois que não
  caiba (um arquivo de outro tipo na série) refaz o cubo em 32 bits a partir do overview. O orçamento
  dos tiles conta os bytes reais (cabem o dobro). No FaR de 21 anos (8999 x 2625), ~375 MB a menos de
  memória de GPU por camada numa GPU integrada, com os mapas idênticos pixel a pixel.
- 1.29.5: o mapa de fundo volta a mostrar o nível mais grosso onde falta um tile fino: um tile que o
  servidor não tem (204/404, todo transparente) não é desenhado (fica guardado sem textura), então o
  tile mais grosso aparece ali; na 1.29.3 ele marcava a pilha e deixava um buraco (o autoteste da
  interface falhou no Linux, e a 1.29.3 e a 1.29.4 não chegaram a ser publicadas).
- 1.29.6: um painel de mapa não pisca mais: uma camada encoberta no mapa principal (outra opaca por cima,
  como 3 arquivos da mesma extensão em 3 abas de mapa) soltava os tiles de detalhe a cada quadro, e o
  painel que a mostra os pedia de novo, alternando entre os tiles e o overview (e relendo do disco as
  páginas de um arquivo intercalado por pixel). Agora ela só os solta quando nenhuma vista os desenhou
  nos últimos 2 quadros (`TileManager::release_unused`).
- 1.30.0: STAC ganha autenticação por `BDC_ACCESS_KEY` no Brazil Data Cube, as coleções Amazonia-1 WFI e
  Landsat GLAD bimestral/anual (`landsat-tsirf-bimonthly-1`, `landsat-tsirf-yearly-1`) e o catálogo
  Copernicus Data Space (CDSE, Sentinel-2 L2A e Sentinel-1 GRD via S3); o Random Forest ganha pesos
  balanceados por classe (`class_weights`), e a ferramenta Texture passa a aceitar faixa fixa de níveis
  de cinza (`fixed_range`, `min_value`/`max_value`) para comparar texturas GLCM entre datas e cenas; a
  classificação ganha pós-processamento OBIA raster-first sobre segmentos SNIC com suavização Bayesiana
  de segmentos e rotulagem (Mean, Median, Majority) e amostragem ativa 2D por incerteza, dissimilaridade
  (DI/AOA) ou confiança soltando pinos no mapa, ligados aos novos kernels do `zeit-core` 3.11.0
  (`9f7b319`).
- 1.30.1: a 1.30.0 com uma correção: o recorte do tile GLAD no id de um item STAC (`glad_tile_in`)
  lia 8 bytes de um id mais curto e entrava em pânico (o teste do DEM, com ids de 1 caractere, falhou
  nas três plataformas, e a 1.30.0 não chegou a ser publicada); agora um id com menos de 8 bytes não
  tem tile.
- 1.31.0: uma só máscara de QA, a do Zeit 3.13.0, ligada por padrão em todo lugar em que uma banda de
  qualidade mascara observações: nuvem, sombra, cirro e neve (não água); as classes se escolhem no
  painel Display, na composição STAC, no MCP (`qa_mask`, `composite.mask`) e na CLI, e `none` mascara
  só os pixels sem dado (ver a seção abaixo).
- 1.32.0: o `level2` na versão do Zeit 3.15.0 (`e3b4742`): cirro pela B10 e os buffers de nuvem (300 m),
  sombra (90 m) e neve (30 m), com os padrões do `zeit.level2`; muda o QAI e o que depende dele. Na busca
  STAC, só o processamento mais recente de cada cena Sentinel-2 entra, e o offset que o Earth Search já
  aplicou não é descontado de novo. A 1.31.0 não chegou a ser publicada: no Linux, a etapa 373 do
  `--selftest-ui` ainda procurava `zeit-cdts>=3.9` num script que pede 3.13. Conferido na cena 23LKC
  (28/07/2023, fusão ImproPhe): os 7 produtos iguais aos do Zeit em todos os pixels.
- 1.33.0: radar. Uma série de VV e VH em valores lineares abre em dB, e toda média de decibéis (ROI, anual,
  sazonal, por classe, MCP) é tirada na potência linear e convertida de volta; a estatística zonal mede a
  grandeza mostrada (o índice, a expressão, a máscara de qualidade), não a banda do arquivo. Corrigido: o
  cache do overview e o de resolução plena não levavam em conta a expressão mostrada, e duas expressões
  que começassem pela mesma banda (VV e VV em dB) podiam receber os valores uma da outra; os caches de
  séries com expressão são refeitos uma vez.
- 1.35.0: radar. Aba *Analysis → Radar* (VV e VH em dB, com a razão ou o RVI embaixo); composição RGB de
  VV, VH e razão, salva no projeto; a série do cursor e dos pins pode ser a média de 3x3, 5x5 ou 7x7 pixels
  (também no `pixel_series` do MCP e nos scripts Python); a visão geral e os níveis intermediários do mapa
  são a média dos pixels, na potência linear; uma linha por órbita no gráfico; Áreas e Polygonize medem a
  grandeza mostrada. Falta: duas órbitas no mesmo dia (hoje um mosaico só), a opção das órbitas no projeto,
  o Sentinel-1 GRD do CDSE sem calibração, e um valor negativo na amostra que impede a abertura em dB.
  (Os quatro feitos na 1.36.0.)
- 1.35.1: o travamento durante leituras remotas no Windows (o fim de uma thread com a libcurl 8.24 dos
  instaladores) resolvido; a barra de título de cada ferramenta é a barra de progresso dela, também colapsada;
  a barra de baixo mostra só a última coisa rodada; os botões principais coloridos; cada ferramenta e diálogo numa
  janela do sistema; composições e downloads param ao cancelar. Falta: ver as janelas novas num Mac.
- 1.35.2: a 1.35.1 com o instalador do macOS, que ela não teve (`CPLCleanupTLS` antes de o GDAL ser usado: SIGBUS;
  agora só no Windows); a versão do Rust do CI fixada (1.101.0), a subir à mão.
- 1.36.0: o tamanho das janelas segue o conteúdo, com mínimo e máximo (autoteste nas fontes 13 e 24); as sobras do
  radar da 1.35.0: duas órbitas no mesmo dia são duas datas, com a hora; a linha por órbita salva no projeto; no CDSE,
  os mosaicos mensais do Sentinel-1 no lugar do GRD sem calibração; poucos valores negativos não impedem os dB. Falta:
  arrastar as bordas à mão, também num Mac; abrir um mosaico do CDSE (precisa de chaves S3) e ver se é linear ou dB;
  `ZEIT_DEFAULTS` diz 365.25 para o `period` do `interpolate`, e o Zeit diz None (o resultado é o mesmo).
- 1.37.0: toda janela abre no centro da principal (só o tamanho é lembrado); colar WKT, GeoJSON ou linhas do QGIS
  com `Ctrl+V` como ROI, camada, pinos ou transecto (`paste_ui.rs`, `janus_geo::paste`; autoteste 440-446); os
  atalhos `Ctrl+Alt+C`, `Ctrl+Alt+V` e `Ctrl+Shift+C` voltam a chegar ao Janus; o guia `site/tsa.html` com o tour
  `--shots tsa`; no gráfico do pixel do TSA, as datas da fenologia são losangos sobre a série; o nome de um mapa de
  resultado fica acima da barra de cores, e a data da série não aparece quando só há resultados à vista. Falta: um
  `Ctrl+V` de verdade no teclado, também num Mac; os GeoPackages em `pasted/` se acumulam; um texto de dezenas de MB
  segura a interface por alguns segundos.
- 2.0.0: o Janus no QGIS (`qgis/`, 3.34 a 4.x): 71 ferramentas no Processing, calculadas pelo Janus em outro processo
  (`janus tools --json`, `janus run job.json`); "Open in Janus" nas camadas do QGIS (`janus open request.json`, pela
  inbox da janela aberta); o plugin posto nos perfis pelo instalador, por Help → QGIS plugin... ou por
  `jn qgis install`; a aba "In QGIS" em 24 guias e a página `site/qgis.html`; 49 paletas novas; a janela aberta
  continua a atender o `open_in_janus` do MCP depois dos primeiros 15 s; o Janus não trava mais ao sair. Testes em
  `qgis/tests`, no CI em QGIS 3.34, 3.40, 3.44 e 4.4 no Linux. Falta: cliques de verdade no QGIS num Mac e no Linux; o
  download do CHIRPS pelo plugin (o servidor estava fora do ar em 2026-12-30).
- 2.1.0: o cubo 3D da série (Analysis > Cube, fases 64 a 71) e a aba Terrain; exportar os dois como imagem ou
  animação; o cubo abre em 1,2 s (um pipeline por vista) e está certo também no adaptador por software do Windows
  (WARP); EMIT L1B/L2A e Planet Tanager abrem como espectro, todas as bandas lidas de uma vez; MNF em um espectro; o
  guia `site/cube.html`. Falta: vídeo integrado, um Mac, a exportação em WebM, o Terrain numa área montanhosa e a
  remoção do contínuo, que espera decisão.

### Máscara de QA única, ligada por padrão (pedido de 2026-12-18)

Decisão do usuário, a mesma convenção do Zeit 3.13.0 (`zeit/_qa.py`): em todo lugar em que
uma banda de qualidade mascara observações no Janus (séries e mapa, gráficos, o `qa()` da
calculadora, a amostragem do aprendizado de máquina, a série e a composição STAC, as
entradas da coregistração, da correção topográfica e do ImproPhe), o padrão mascara
**nuvem, sombra, cirro e neve**, mais os pixels sem dado. Quem não quiser mascarar tem a
opção, mas precisa pedir explicitamente: desmarcar tudo (ou `none`) mascara só os pixels
sem dado.

- **Água fora do padrão**, de propósito: mascarar água esconde área queimada que o Fmask e
  o Sen2Cor chamam de água, reservatórios, enchentes, arroz irrigado, rios que mudam de
  lugar e os índices de água. Quem quiser marca Água.
- **Escolha das classes**: caixas Nuvem, Sombra, Cirro, Neve e Água sob a regra de
  qualidade no painel Display e na composição STAC; MCP `qa_mask` na série e
  `composite.mask`; CLI `--stac-composite METODO[;yearly][;mask=cloud,shadow,snow|none]`.
- **Ferramentas com lógica própria de QA mantêm a original**: CCDC, S-CCD, CODED, NDFI e
  Tmask (leem os códigos do Fmask como os métodos originais).
- **O que muda para o usuário**: o Landsat passa a mascarar também cirro e a exigir o bit
  de céu claro (bit 6); o SCL passa a manter a classe 7; o HLS também mascara o bit 0
  (sem uso na v2.0); a composição STAC, que seguia a regra antiga do Janus, segue a nova;
  a ferramenta MCP com `qa_band` sem regra agora deduz a regra do nome da banda (antes não
  mascarava nada, em silêncio) ou pede `qa_rule`; projetos salvos antes reabrem com o novo
  padrão; os caches de overview de séries mascaradas por QA são refeitos; os scripts da
  *Copy Python* que mascaram com QA pedem `zeit-cdts>=3.13`. Para o comportamento antigo
  do Landsat: desmarcar Cirro (o bit de céu claro continua exigido).
- **Teste de paridade** com uma tabela gerada pelo Zeit, para o Janus e o Zeit não
  divergirem nas classes e nos códigos.
- Documentação: a tabela das classes está em `docs/usage.md` (A máscara de qualidade),
  com ligações nas páginas do site.
- Versão: 1.31.0.

### O que falta, comparado ao ENVI (levantamento de 2026-11-05)

Comparação com o ENVI: nas séries o Janus já faz mais do que ele, e o que
falta está no processamento de imagem antes da série. Ficaram estas sete
ideias, na ordem em que eu faria (as que mudam o resultado das análises que o
Janus já faz vêm primeiro). Também ficaram de fora, por encaixe menor ou por
puxarem para outro programa: filtros espaciais (convolução, morfologia, FFT),
classificadores clássicos (máxima verossimilhança, SVM, ISODATA), cadeia de
objetos (atributos de segmentos e regras), o hiperespectral avançado
(endmembers por PPI e N-FINDR, bibliotecas espectrais, detecção de alvos e
de anomalias por RX), SAR polarimétrico e interferométrico, termal, LiDAR,
layout de mapa e um construtor gráfico de fluxos.

**Estado em 2026-12-29:** feitas as de 1 a 5 (o 3 sem o Tasseled Cap no Display e na
calculadora); a 6 em aberto (o ImproPhe cobre parte); a 7 em parte (o Fmask do
Sentinel-2 L1C).

**Regras de sempre:** implementar pelos artigos, nunca traduzir código
sem licença ou de licença incompatível (o núcleo do Zeit e o Janus são GPL-3.0-or-later); comparar com a implementação original em
resultado **e em tempo**; testes em dados gerados no próprio teste (um
deslocamento, uma nuvem ou uma mudança conhecidos); um guia no site; o
`--selftest-ui` cobrindo a janela nova; no máximo 8 threads.

1. **Co-registro entre datas** (Tools → Data preparation). **Feito (1.22.0).**
   - **Por quê:** um deslocamento de meio pixel entre datas (Landsat contra
     Sentinel-2, órbitas diferentes, cenas antigas) vira "mudança" nas bordas
     de talhões, estradas e rios, e LandTrendr, CCDC e BFAST o detectam como
     quebra. A Harmonize junta Landsat e Sentinel-2, mas não as alinha.
   - **O quê:** escolher uma data ou composição de referência; o deslocamento
     de cada data (global e local), mostrado numa tabela e como setas no
     mapa; a série corrigida (COGs ou VRTs) e o relatório dos
     deslocamentos.
   - **Como:** correlação de fase (espectro cruzado pela FFT) em janelas
     sobre uma grade de pontos, como o AROSICS (Scheffler et al. 2017),
     subpixel; pontos ruins tirados por RANSAC; o `GDALWarp` com os GCPs
     (afim ou polinomial). A banda de referência é o NIR ou o vermelho, nas
     áreas sem nuvem pela banda de qualidade.
   - **Teste/comparação:** deslocamentos conhecidos em imagens sintéticas
     (inteiros e subpixel); contra o AROSICS (resultado e tempo) num par
     Sentinel-2 × Landsat real.

2. **Normalização BRDF (NBAR) e correção topográfica** (Data preparation). **Feito** (NBAR na
   1.17.0, topográfica na 1.22.0).
   - **Por quê:** o ângulo de visada (Sentinel-2 de ±10°, Landsat 7 e 8 em
     faixas vizinhas) e o do sol ao longo do ano mudam a reflectância sem
     mudar a superfície; em relevo, a vertente sombreada no inverno parece
     outra classe. Isso aparece como sazonalidade falsa e como degraus na
     série. A Harmonize faz só o ajuste de banda do HLS.
   - **O quê:** NBAR pelo fator c, com os coeficientes fixos do MODIS (Roy
     et al. 2016 e 2017, como faz o HLS), para um ângulo solar padrão;
     correção topográfica pelo C (Teillet et al. 1982) ou SCS+C (Soenen et
     al. 2005), com o MDE baixado pelo STAC (Copernicus DEM) ou aberto do
     disco.
   - **Como:** os ângulos de cada cena (as bandas SZA/SAA/VZA/VAA do Landsat
     Collection 2, a grade de 5 km do `MTD_TL.xml` do Sentinel-2, o item do
     STAC); o c da correção C estimado por banda e por classe de cobertura
     (ou numa máscara de vegetação); declividade e aspecto calculados na
     grade da série, só para a correção, sem expor ferramentas de terreno.
   - **Teste/comparação:** contra os produtos HLS (que já trazem o fator c)
     nas mesmas cenas; a correção topográfica contra o FORCE (no WSL) ou o
     `topocorr` do pacote `landsat` do R; a dispersão das vertentes norte e sul antes e depois.

3. **Tasseled Cap e MNF** (Spectral analysis; o Tasseled Cap também no
   Display e na calculadora). **Feitos** como ferramentas (TC na 1.17.0, MNF na
   1.22.0); falta o TC no Display e na calculadora.
   - **Por quê:** o TC (brilho, verdor, umidade e o ângulo) é a entrada usual
     do LandTrendr (TCW, TCA) e de muitas classificações; o MNF separa o
     ruído do sinal num espectro e numa data de muitas bandas, melhor que o
     PCA que existe hoje.
   - **O quê:** o TC pelos papéis das bandas, com os coeficientes de cada
     sensor e nível (Crist 1985 para reflectância de superfície do TM; Huang
     et al. 2002 para ETM+; Baig et al. 2014 para OLI; Sentinel-2 por um
     conjunto publicado), dizendo para qual nível cada conjunto vale; MNF
     (Green et al. 1988) com o ruído estimado pela diferença entre vizinhos,
     os componentes como camada e o MNF inverso (para limpar ruído).
   - **Teste/comparação:** o TC contra o `tasseledCap` do RStoolbox (R) e os
     coeficientes publicados; o MNF contra o pacote `spectral` (SPy) do
     Python.

4. **EOF temporal e mapas de correlação com defasagem** (Temporal dynamics;
   a correlação também na calculadora).
   - **Por quê:** a pergunta do clima e da vegetação ("onde o NDVI responde à
     chuva, e com quanto atraso?") e a variabilidade dominante de uma série
     (o primeiro modo de um cubo de NDVI costuma ser o El Niño). O painel
     Scatter compara regiões, não faz o mapa.
   - **O quê:** EOF pelas anomalias (sazonalidade tirada ou não): os modos
     espaciais como mapas, as séries de amplitude no gráfico, a variância
     explicada, a regra de North et al. (1982) para os modos separáveis, o
     varimax opcional. Correlação de Pearson ou Spearman pixel a pixel entre
     duas séries casadas por data (como a calculadora casa), defasagens de 0
     a k meses: mapas do r, da melhor defasagem e do p, com o tamanho de
     amostra efetivo pela autocorrelação (Bretherton et al. 1999) e o FDR
     dos testes em conjunto (Wilks 2016). Na calculadora:
     `corr(ndvi, chuva, lag=1m)`.
   - **Como:** SVD aleatorizado sobre datas × pixels (os pixels ponderados
     pela área), em blocos; a correlação em blocos de linhas, todas as datas
     do bloco na memória.
   - **Teste/comparação:** contra o `xeofs` ou o `eofs` e o `xarray.corr`
     (resultado e tempo) num cubo de NDVI com uma série de chuva do ERA5.
   - **Feito (1.21.0, fase 63):** no Zeit 3.8.0 (anomaly.rs, correlation.rs,
     eof.rs; EOF exata contra eofs/xeofs a 1e-14, r igual ao xr.corr, 3-8×
     mais rápido) e no Janus (eof.rs, correlation.rs, modes.rs, shots_eof.rs;
     mapas iguais aos do zeit.eof a 3e-6). A chuva é o CHIRPS v3 (o ERA5 do
     Planetary Computer acaba em 2020-12).

5. **CVA, iMAD e o teste omnibus de Wishart para radar** (Change detection). **Feito (1.22.0).**
   - **Por quê:** a mudança entre duas datas com todas as bandas, não com um
     índice; e a detecção de mudança própria do Sentinel-1, que o filtro de
     speckle prepara mas não faz.
   - **O quê:** CVA (Malila 1980), magnitude e direção da mudança (a direção
     diz o tipo: perda de vegetação, água, solo); iMAD (Nielsen 2007), a
     probabilidade de não mudança pelo qui-quadrado e, de quebra, os pixels
     invariantes para a normalização radiométrica relativa entre datas
     (Canty & Nielsen 2008); o teste omnibus de Wishart (Conradsen et al.
     2016) numa série de Sentinel-1 em duas polarizações (só a diagonal, como
     no Earth Engine de Canty et al. 2020): a data, a frequência e o sentido
     das mudanças, com o número de looks equivalente (4,4 no IW GRDH, como no
     filtro de Lee).
   - **Teste/comparação:** mudanças conhecidas em imagens sintéticas; o iMAD
     e o omnibus contra o código Python de Canty (a licença conferida antes
     de lê-lo), em resultado e tempo; o guia do Sentinel-1 em Rondônia.

6. **Fusão espaço-temporal (STARFM, ESTARFM)** (Data preparation).
   - **Por quê:** a série densa de uma imagem grossa (MODIS, VIIRS: diária)
     com a resolução de uma fina (Landsat, Sentinel-2: a cada 5 a 16 dias, e
     menos com nuvem); a fenologia e a detecção de mudança rápida pedem as
     duas coisas.
   - **O quê:** STARFM (Gao et al. 2006) e ESTARFM (Zhu et al. 2010) com
     pares de datas fina × grossa da mesma área; a imagem grossa baixada pelo
     STAC (MOD09GA e VIIRS no Planetary Computer) e reprojetada na grade da
     fina; o resultado como série que abre como camada, as datas previstas
     marcadas.
   - **Teste/comparação:** prever uma data fina que existe e medir o erro;
     contra uma implementação de referência (a escolher, a licença
     conferida) em resultado e tempo.

7. **Detecção de nuvem sem banda de qualidade** (Data preparation, junto ao
   Tmask). **Em parte** (1.18.0): o Level 1C para reflectância acha nuvem, sombra
   e neve pelo Fmask no Sentinel-2 L1C; faltam as outras imagens e a rede.
   - **Por quê:** o Janus mascara nuvem pela banda QA (Fmask, `QA_PIXEL`,
     SCL) e o Tmask acha o que ela perdeu, mas uma imagem sem QA (CBERS,
     cenas antigas, produtos TOA, um recorte exportado sem ela) fica sem
     máscara.
   - **O quê:** nuvem, sombra (projetada pelos ângulos do sol e uma altura
     de nuvem) e neve pelas bandas: as regras do Fmask (Qiu et al. 2019) e,
     para o Sentinel-2, uma rede (s2cloudless ou uma U-Net treinada no
     CloudSEN12, se a licença dos pesos permitir), na GPU como as outras
     redes; a máscara vira a banda de qualidade da série.
   - **Teste/comparação:** contra o Fmask, o s2cloudless e a SCL nas cenas
     que têm QA (acurácia e tempo).

### Depois da 1.19: calibrar, figuras, entrada, clima, falhas (fases 58–62, 2026-11-18)

Uma análise do que falta (pedida em 2026-11-18) concluiu que em métodos o
Janus já faz mais que as ferramentas próximas (TimeSync, ENVI, sits) e que
o que falta é o fim do caminho: escolher bem os parâmetros, levar o
resultado a uma figura, trazer um usuário novo para dentro, ver a série ao
lado do clima e saber quando o programa caiu. Conferido no código antes de
escrever: o gráfico e as abas do Analysis só dão CSV; o PNG do mapa tem
barra de escala, legenda e o rótulo da data, sem grade de coordenadas nem
seta do norte (`PngOptions`, `export_map.rs:28`); não há tela de primeira
execução, dados de exemplo nem link do app para o site (os parâmetros têm
o `help` do manifesto no hover, `zeit.rs:987`); o gráfico tem um eixo Y só;
os catálogos do STAC não têm clima (`janus-cube/src/stac.rs:34`); a sessão
é salva a cada 60 s (`project.rs:756`), mas não há gancho de panic nem
relatório de falha. Ficaram de fora desta leva: a atribuição da causa da
mudança (descartada pelo usuário em 2026-11-18), o monitoramento incremental, a integração com o
Earth Engine, um sistema de plugins e a tradução da interface.

As regras de sempre (as do levantamento do ENVI acima) valem: pelos
artigos, comparar com o original em resultado e em tempo quando houver um,
dados de teste gerados no teste, guia no site quando a fase for visível,
`--selftest-ui` e a auditoria de layout (`--shots layout`) cobrindo as
janelas novas, no máximo 8 threads. A ordem vai das pequenas e
independentes para a maior: 58, 59, 60, 61, 62.

#### Fase 58 — Relatório de falha

- **Por quê:** quem não sabe reportar some sem deixar rastro. O histórico
  tem falhas que só aconteciam no `janus.exe` (o heap do mimalloc com o
  GDAL, o pool de fontes do GDAL por thread): sem o backtrace, a GPU e a
  versão, cada uma levou horas para ser reproduzida.
- **O quê:**
  1. Pânicos do Rust: `std::panic::set_hook` no `main.rs` (janela e
     `jn mcp`) grava `crashes/crash-<data-hora>.txt` na pasta de dados do
     Janus: versões do Janus, do zeit-core (a revisão) e do GDAL, o
     sistema, o adaptador e o backend do wgpu, as threads das
     configurações, o nome da thread, o backtrace
     (`Backtrace::force_capture`) e as últimas ~200 linhas do log (um anel
     no logger que já existe). O gancho não toca no estado do app (pode
     estar emprestado): a sessão fica com o último salvamento automático.
  2. Falhas nativas (GDAL, drivers, acesso inválido), que o gancho não
     pega e são as que mais aconteceram: os crates `crash-handler` e
     `minidumper` (Embark, MIT/Apache-2.0; conferir a licença antes) com o
     minidump gravado por um processo vigia, ao lado do mesmo `.txt` com o
     que se souber.
  3. Na abertura seguinte, um aviso: *Janus fechou inesperadamente em ...*,
     com *Restaurar a sessão* (a do salvamento automático), *Abrir a
     pasta*, *Copiar o relatório* e *Abrir uma issue* (o navegador com o
     título e o corpo preenchidos na URL, cortados no limite do GitHub; o
     usuário vê tudo antes de mandar). Nada é enviado sozinho, sem
     telemetria; caminhos de arquivo podem ter nomes de pessoas, por isso o
     texto aparece antes de qualquer envio.
- **Teste:** uma opção oculta `--crash-test panic|native` que provoca a
  falha; o teste confere o arquivo, os campos e o aviso na abertura
  seguinte (o autoteste da UI abre de novo depois da falha provocada). Nos
  três sistemas no CI.

- **Feito (2026-11-18, 1.20.0):** `crash.rs` (o gancho de panic, o anel
  de 200 linhas do log, o marcador `running-<pid>.json`, a URL da issue),
  `crash_ui.rs` (o aviso com *Restaurar a sessão*, *Abrir a pasta*, *Copiar o
  relatório*, *Abrir uma issue*, *Dispensar*; a opção oculta `--crash-test
  panic|native`) e os estágios 330-333 do `--selftest-ui`. Difere do plano: as
  falhas nativas viram minidump só no Windows, no próprio processo
  (`SetUnhandledExceptionFilter` e `MiniDumpWriteDump`, sem os crates
  `crash-handler` e `minidumper` nem processo vigia); no Linux e no macOS
  fica o marcador de saída suja (um processo que sumiu sem fechar), que avisa
  na abertura seguinte sem minidump. O aviso aparece quando há um marcador de
  uma execução que acabou, não por qualquer relatório (um pânico de thread
  capturado não é um fechamento). `JANUS_DATA_DIR` troca a pasta de dados (para
  os testes).

#### Fase 59 — A porta de entrada

- **Por quê:** com 34 métodos, o FORCE, as redes e a validação, o maior
  risco agora é o usuário novo não saber por onde começar. Os guias do
  site são bons, mas o app não aponta para eles.
- **O quê:**
  1. **Boas-vindas** na primeira execução (e por Help → Welcome): *Abrir
     dados de exemplo*, *Abrir uma pasta*, *Buscar no STAC*, os projetos
     recentes e os guias (o *Qual método?* de `methods.html` em destaque).
     Some quando há uma sessão a restaurar ou quando o usuário desmarca
     *Mostrar ao abrir*.
  2. **Dados de exemplo**: os recortes dos guias (o NDVI anual de Rondônia
     do LandTrendr primeiro; depois o da fenologia e o da validação),
     baixados sob pedido de um asset de release do repositório (`sample-data`,
     com o hash conferido) para a pasta de dados, com progresso, e abertos
     já com o estilo do guia (um projeto `.janus` junto). Medir o tamanho
     de cada um antes; Landsat é domínio público, os demais com a licença
     anotada.
  3. **"?" em cada janela de ferramenta** (Zeit, calculadora, validação,
     STAC, Classification, TSA, ARD): abre a página do método no site
     (`landtrendr.html`, `ccdc.html`...) ou a seção do `docs-usage.html`. O
     endereço vem do manifesto do Zeit (um campo `doc_url`, gerado como o
     `category`, para os dois ficarem iguais) ou de uma tabela do Janus para
     as ferramentas nativas.
  4. **O hover dos parâmetros** com o padrão e, quando houver, a
     referência (conferir se o `help` do manifesto já traz os artigos;
     senão, um campo `refs` no Zeit).
- **Teste:** autoteste com uma pasta de dados vazia (a tela aparece, o
  exemplo abre a partir de um asset local falso); a auditoria de layout da
  tela nova a 10–28 px; um teste que confere que todo `doc_url` existe em
  `site/`.

  **Feito (2026-11-18, 1.20.0)**: `welcome.rs`. A janela *Welcome to Janus*
  (só Help → Welcome: a abertura automática foi tirada a pedido do usuário,
  que quer o Janus abrindo vazio): *Open
  sample data...*, *Open folder...*, *Search STAC...*, os projetos recentes e
  os guias (*Which method?* em destaque). Os dados de exemplo vêm de um
  manifesto (`SAMPLES_URL`, um asset da release `sample-data-v1`;
  `JANUS_SAMPLES_URL` troca por uma URL ou caminho) e são baixados como uma
  tarefa (fila de downloads, progresso, Cancel) para `<pasta de dados>/samples/<id>/`,
  com o SHA-256 conferido (o arquivo que não confere é apagado) e abertos
  como File → Open; sem rede a janela diz e usa a última lista. O "?" abre a
  página do guia no site em cada janela de ferramenta (as 40 do Zeit, a
  calculadora, a validação e o Alerts, TSA, ARD, Classification, STAC,
  campos, regularizar, speckle, harmonizar, reprojetar, rasterizar,
  poligonizar, zonal, perfis, montar e salvar série): o endereço vem de
  `site/data/methods.json` (embutido) e de uma tabela do Janus, sem mudar o
  Zeit (o `doc_url` do manifesto ficou de fora: o Janus já tem os dois).
  O hover dos parâmetros ganhou "Default: ..." (só 14 das 235 `help` citam um
  artigo: as referências por parâmetro dependem de um campo `refs` no Zeit).
  Testes: o de que toda página existe em `site/` (e as âncoras), o do
  manifesto, do SHA-256 e do endereço, o autoteste 345-349 e a auditoria de
  layout (*welcome* e *samples*). `tools/make_sample_manifest.py` e
  `tools/samples.example.json`. **Faltava**: os recortes dos guias e o asset da
  release `sample-data-v1` com o `samples.json`, o estilo do guia e um `.janus`
  junto de cada exemplo, e o NDVI da fenologia e o da validação. **Em parte**: a
  release `sample-data-v1` está publicada com o `samples.json` e o NDVI anual de
  Rondônia; seguem em aberto o estilo, o `.janus` e os outros dois exemplos.

#### Fase 60 — Figuras: o gráfico, o Analysis e o mapa

- **Por quê:** quem publica refaz no R ou no matplotlib cada gráfico do
  Janus, porque só sai CSV. No mapa, os revisores pedem a grade de
  coordenadas e a seta do norte.
- **O quê:**
  1. **Save figure...** no gráfico da série e em cada aba do Analysis
     (Dates, Seasonal, Classes e o Sankey, Scatter, Trend test, Areas,
     Zonal, Bands, Cycles) e no transecto: **PNG** e **SVG** (texto como
     texto, editável no Inkscape ou no Illustrator); o tamanho em mm (uma
     coluna de 85 mm, duas de 180 mm, ou livre) e a resolução (300 ou
     600 dpi), a fonte em pt, fundo branco ou transparente, e as cores de
     um tema claro de figura qualquer que seja o tema da interface (uma
     figura escura num artigo não serve). Também *Copy image* para a área
     de transferência.
  2. **Como:** um `figure.rs` que roda o mesmo código de desenho do painel
     num `egui::Context` sem janela, do tamanho da figura e no estilo dela,
     e recebe as `Shape` da saída: o SVG converte as formas (segmentos,
     caminhos, retângulos, texto; malhas como imagem embutida); o PNG
     tessela e desenha fora da tela como o PNG do mapa já faz. Assim um
     escritor só serve todos os painéis feitos com o `egui_plot` e os
     desenhados à mão. O `svg_bars` do relatório de validação
     (`validation_tabs.rs:96`) pode passar a usá-lo.
  3. **No PNG do mapa** (`PngOptions`): a grade de coordenadas (longitude e
     latitude, ou o CRS da camada) com os rótulos nas bordas, a seta do
     norte (girada pela convergência da quadrícula numa projeção; omitida
     quando o norte não é para cima) e um título livre. As mesmas opções
     nos quadros da animação. Sem compositor de layout: isso fica no QGIS.
- **Teste:** o SVG lido de volta por um leitor de XML no teste (as formas
  e os textos esperados de um gráfico conhecido); o PNG no tamanho pedido
  em pixels (mm × dpi); a grade em lugares conhecidos de um raster
  sintético em UTM e em EPSG:4326; autoteste e auditoria da janela de
  figura. Comparar o tempo com o matplotlib num gráfico igual
  (informativo).
- **Feito (2026-11-18, 1.20.0)**: `figure.rs` roda o código de desenho do
  painel (uma closure sobre `egui::Ui`) num `egui::Context` sem janela, do
  tamanho da figura (1 pt = 1/72 pol, a fonte em pt é a da figura) e no tema
  claro de figura (`theme::FigureScope`, Inter, nunca o tema escuro da
  interface), e recebe as `Shape`. O SVG (`Rendered::to_svg`) escreve caminhos,
  retângulos, círculos e **texto como `<text>`** (uma linha da galley por
  elemento, na fonte, tamanho e cor da seção; editável no Inkscape), `clipPath`
  por recorte e as malhas (o gradiente sob a série, a imagem da densidade do
  Scatter, o espectrograma do Cycles, o transecto) como PNG embutido. O PNG é
  desenhado **pela CPU** (`Rendered::to_rgba`: os triângulos tesselados sobre o
  atlas de fontes, com o anti-aliasing das bordas do egui), com o dpi no
  arquivo (chunk pHYs); desvio do plano, que dizia "fora da tela na GPU como o
  PNG do mapa": o rasterizador de CPU roda no job de fundo, dispensa o
  dispositivo e deixa o teste do tamanho (mm × dpi) rodar no CI sem GPU.
  `figure_ui.rs`: a janela única *Save figure...* (uma coluna 85 mm, duas
  180 mm ou livre, altura, PNG 150/300/600 dpi ou SVG, fonte em pt, fundo
  branco ou transparente, *Save to* com Browse... e o aviso de substituição
  como as exportações, *Copy image*) e o arquivo escrito no job de fundo
  (File → Exports). Os painéis voltaram a ser desenhados pelo mesmo código: o
  gráfico da série (`series_plot`, separado da barra de controles; a linha e a
  etiqueta da data e o inspetor ficam de fora da figura) e as abas do Analysis
  (`analysis_tab`) com os controles em `figure::chrome` (rodam numa `Ui`
  invisível fora da figura: as escolhas continuam lidas, nada é pintado nem
  ocupa lugar). **Save figure...** em: gráfico da série, Seasonal (anos
  sobrepostos e mapa de calor), Cycles, Bands, Classes (as partes: porcentagens,
  Sankey, transições), Scatter, Areas, Zonal e transecto. **Fora**: Trend test
  (é uma tabela), Dates e Atlas (são mapas); o `svg_bars` do relatório de
  validação continua como estava; a comparação de tempo com o matplotlib não
  foi feita. No PNG do mapa (`PngOptions` e os quadros da animação):
  `graticule` (0 nenhuma, 1 longitude/latitude pela transformação exata do PROJ
  em qualquer CRS, linhas curvas onde o CRS curva, 2 as unidades do CRS da
  camada; passos redondos: 1/2/5·10ⁿ m, ou segundos, minutos e graus; valores
  nas bordas, meridianos embaixo e paralelos à esquerda), `north_arrow` (canto
  superior direito, inclinada pela convergência da quadrícula no centro do
  mapa; sem CRS a caixa fica desabilitada e nada é desenhado) e `title`
  (`ShortText`, 120 bytes, para `PngOptions` seguir `Copy`), em `graticule.rs`
  com `canvas.rs` (`fill_polygon`). Testes: o SVG de um gráfico conhecido lido
  por um verificador de XML escrito no teste (caminhos e textos esperados), a
  linha de base do texto contra o PNG, o PNG em mm × dpi e com o pHYs, a grade
  em UTM 21S (EPSG:32721) e em EPSG:4326 em lugares conhecidos e a convergência;
  o autoteste (335-338) abre a janela no gráfico, numa aba do Analysis e no
  transecto, escreve PNG e SVG e confere os tamanhos, e exporta o mapa com
  grade, seta e título.

#### Fase 61 — A série ao lado do clima

- **Por quê:** o `corr(x, y, lag=)` da 1.19.1 pergunta onde o NDVI
  responde à chuva e com que atraso, mas o gráfico não mostra as duas
  séries juntas (um eixo Y só, `chart.rs`) e nenhum catálogo traz a
  chuva: o usuário precisa trazer um NetCDF.
- **O quê:**
  1. **Eixo Y da direita**: o menu de uma série no gráfico (ou de uma
     camada) põe ela no eixo da direita, com a faixa e o *Y = map range*
     próprios; o estilo por série (a chuva em barras, o NDVI em linha); as
     listras continuam da série da esquerda; a legenda diz o eixo de cada
     uma. Sugerido (não automático) quando as faixas diferem mais de 10×.
     Com um `corr(..., lag=k)` na calculadora, *Deslocar pela defasagem*
     mostra y adiantada k, a correlação vista no gráfico.
  2. **Dados de clima** (File → Climate data..., e no MCP): **CHIRPS**
     (chuva, 0,05°, de 1981; mensal, pêntada e diária) lido no lugar pelo
     `/vsicurl/` dos arquivos do Climate Hazards Center só na caixa do
     mapa; depois **ERA5** pela coleção `era5-pds` do Planetary Computer
     (dois itens por mês, um com as variáveis de análise e outro com as de
     previsão), agregado a diário ou mensal. Conferir antes, para cada
     fonte: o endereço e o formato (COG ou não), a licença e a atribuição
     (CHIRPS de domínio público; ERA5 com a licença do Copernicus) e se o
     TerraClimate (mensal, 4 km) vale a pena como terceira. A série abre
     como camada na sua grade grossa; a calculadora já casa grades
     diferentes por data.
- **Feito (2026-11-18, 1.20.0): item 1** (o eixo da direita; os dados de
  clima, item 2, vêm no bloco seguinte). `chart_axis.rs`: o menu *Series axes* do
  gráfico (com *All visible layers* e duas camadas ou mais) dá a cada camada
  *Right axis*, *Bars* (barras desde 0, largura 0,8 do passo mediano) e, para
  uma camada que é o resultado de `corr(x, y, lag=k)` da calculadora (o
  `provenance.json` da rodada guarda o programa e os apelidos das camadas),
  *Shift y by the lag (k)* (as datas de y mais k dias, semanas, meses de
  calendário, anos ou observações; desligado de início). O egui_plot 0.37 só
  tem uma escala Y: a série da direita é desenhada por um mapa afim
  `y' = a·y + b` para a escala da esquerda, e os dois eixos são ajustados
  juntos (o mesmo número de intervalos, 3 a 10, em passos redondos 1/2/5×10^k,
  o que desperdiça menos das duas faixas; as marcas da esquerda são as da
  direita e o espaçador de grade vem das duas), o rótulo da direita é o mapa
  inverso (`AxisHints` com `HPlacement::Right`). O `AsShown` leva o mapa: o
  gráfico, as bandas, a densidade, a área sob a série e os modelos ajustados
  passam por ele, o inspetor e as dicas mostram os valores reais (o ponto do
  inspetor vai para a posição desenhada). A legenda diz *(right)* e
  *(shifted +k)*. O *Y = map range* da direita (*Right axis = map range*) usa
  a faixa de cores da camada; as listras continuam as da série do cursor da
  camada ativa. A dica quieta: com faixas que diferem mais de 10×, o texto do
  *Right axis* diz isso (nada abre sozinho). Sem camada na esquerda não há
  eixo da direita (a única escala é a da esquerda). Não vai ao `.janus`: as
  opções do gráfico (estilo, valores, tendência) também não vão. Testes: o
  mapa e suas marcas, a faixa degenerada (min = max), os atrasos em dias,
  meses e observações, o `corr(` no texto da calculadora; autoteste
  350-354 (A e `A * 300` com o corr de lag 2: as marcas, os números do eixo
  da direita no SVG da figura, a legenda, as barras, o deslocamento).
- **Feito (2026-11-18, 1.20.0): item 2** (os dados de clima; CHIRPS sim,
  ERA5 não). `climate.rs`: *File → Climate data...* (também na paleta) e a
  ferramenta `climate_data` do MCP. Endereços achados (listando os diretórios
  do CHC): `https://data.chc.ucsb.edu/products/CHIRPS/v3.0/` com `monthly/global/cogs/chirps-v3.0.AAAA.MM.cog`
  (de 1981.01 a 2026.10), `pentads/global/cogs/chirps-v3.0.AAAA.MM.P.cog` (P de
  1 a 6, seis por mês) e `daily/final/rnl/cogs/AAAA/chirps-v3.0.rnl.AAAA.MM.DD.cog`
  (o diário é o pentádico espalhado pelo ERA5, "rnl"; há também `sat` do IMERG
  desde 1998, não oferecido); as dekads só têm `tifs/` (não COG: ficaram de
  fora). A caixa (visível, ROI ou W,S,E,N) vira uma janela de pixels da grade
  de 0,05° (7200 x 2400, 60°S-60°N; uma caixa fora diz isso), lida de cada COG
  pelo `/vsicurl/` (só a caixa; sem procurar arquivos laterais: o servidor
  responde 429 a muitas sondas), um GeoTIFF por data (`chirps_AAAA-MM.tif`,
  `chirps_AAAA-MM-DD.tif`; a data no nome é o que o Build series lê) em
  `results/climate/<fonte>_<caixa>_<período>` (ou a pasta digitada), numa tarefa
  da fila de downloads (dois arquivos por vez, três tentativas cada; o que já
  está na pasta é mantido, então baixar de novo refaz só as datas que falharam).
  Abre como camada "CHIRPS rainfall (mm/month)" com a série estudada continuando
  ativa, e o gráfico a desenha em barras (`Look.bars`, uma linha); passá-la ao
  eixo da direita é o menu *Series axes*. A janela mostra o crédito (domínio
  público, CC BY 4.0; Funk et al., CHIRPS3, Scientific Data, doi:10.1038/s41597-026-07096-4;
  repositório doi:10.15780/G2JQ0P) e os arquivos o levam nos metadados, com
  `ATTRIBUTION.txt` e `climate.json` na pasta. **ERA5 ficou de fora:** a coleção
  `era5-pds` do Planetary Computer é Zarr v2 (blosc/zstd, chunks de 372 horas x
  150 x 150, horário, 720 x 721 x 1440 por variável e mês, SAS pelo
  `sign_planetary("era5-pds", "cpdataeuwest", "era5")` e `/vsiaz/era5/...`) e o
  GDAL do Janus a abre e lê no lugar (teste `era5_zarr_opens_in_janus_gdal`,
  `--ignored`), mas a coleção **termina em 2020-12** (1979-01 a 2020-12: os
  blobs de 2021 em diante dão 404 e o STAC não tem itens depois), o que não
  cobre as séries de Landsat/Sentinel de hoje; agregar a mensal/diária
  também pede o salto da longitude 0-360 e a convenção das acumulações
  (rótulo da hora final). Fica para quando houver outra fonte ou o PC for
  atualizado (o TerraClimate, mensal de 4 km, não foi avaliado). Testes: as
  URLs e os nomes por fonte, os meses, a caixa na grade de 0,05° (bordas, os
  limites de 60°N/S e 180°, caixa fora), o orçamento e as checagens do período,
  um download de uma pasta local de meses falsos (valores, origem, metadados,
  mês faltando, manter os que já existem); autoteste 365-369 (uma pasta falsa de
  três meses minúsculos, a janela, o download, a camada com 3 datas e os
  valores, barras no gráfico). A comparação com o rasterio contra o servidor
  real (`real_chirps_month_for_a_small_box`, `--ignored`, e `compare_chirps.py`)
  **não foi rodada**: o servidor do CHC deixou de aceitar conexões na porta 443
  deste computador depois da varredura dos diretórios (as sondas de arquivos
  laterais do GDAL tiram 429), e continuava assim horas depois.
- **Teste:** os valores do CHIRPS num ponto iguais aos do arquivo lido pelo
  rasterio; a agregação do ERA5 igual ao `resample` do xarray, em
  resultado e em tempo; o eixo da direita num autoteste (duas séries de
  faixas 0–1 e 0–300).

#### Fase 62 — Calibrar os parâmetros nas amostras

- **Por quê:** o LandTrendr tem uns dez parâmetros, o CCDC, o BFAST e o
  CODED vários, e o mapa depende muito deles: algoritmos e ajustes
  diferentes dão mapas de perturbação bem diferentes na mesma área (Cohen
  et al. 2017, *Forests* 8: 98; o ensemble de Cohen et al. 2018, *RSE*
  205). Hoje o ajuste é feito no olho em poucos pinos, o que embute um
  viés. O Janus já tem as peças: pontos interpretados com a data da
  mudança (`Label::events`, `janus-validation/src/labels.rs`), o ajuste ao
  vivo nos pinos, a concordância das datas a ± k anos (`date_agreement`,
  `estimate.rs:386`) e a comparação de mapas.
- **O quê:** *Tune on samples...* na janela das ferramentas que dão datas
  de mudança (LandTrendr, CCDC, S-CCD, BFAST e o Lite, BFAST Monitor,
  CODED, EWMACD, BEAST):
  1. **Referência**: os pontos de um projeto de validação ou de
     interpretação (com mudança e o ano, ou sem mudança), ou uma camada
     vetorial com um campo de data (vazio = sem mudança); a janela de anos
     em que conta.
  2. **A separação**: os pontos que calibram não podem estimar a acurácia
     (a acurácia sairia otimista). Com outro conjunto, nada a fazer. Com o
     mesmo projeto, um sorteio dentro de cada estrato (30% por padrão,
     reprodutível pela semente) marca os pontos de calibração; a acurácia
     usa o resto com os mesmos pesos de estrato, o que segue sendo uma
     amostra aleatória estratificada (estimadores sem viés) com erros
     maiores; o painel de acurácia e o relatório dizem quantos pontos
     foram para a calibração. Calibrar nos pontos da acurácia é recusado,
     com o porquê.
  3. **A busca**: o usuário escolhe os parâmetros que variam (por padrão os
     três ou quatro mais influentes de cada ferramenta, marcados no
     manifesto do Zeit por um campo `tune`, com faixa e escala, linear ou
     log); N conjuntos (200 por padrão) por hipercubo latino, mais o padrão
     e o atual. As séries dos pontos são lidas uma vez em resolução total;
     cada conjunto roda o ajuste de pixel do Zeit em todos os pontos, nas
     threads (custo: pontos × conjuntos × o custo por pixel do manifesto;
     a estimativa antes, como a das rodadas; 300 pontos × 200 conjuntos do
     BFAST a ~3 ms dá ~25 s em 8 threads).
  4. **Os escores** de cada conjunto: omissão e comissão da mudança, o F1,
     a parte das datas a ± k anos e o erro médio da data; pelos pontos (é
     calibração, não estimativa de área), com a ponderação pelos estratos
     como opção.
  5. **O resultado**: a tabela dos conjuntos ordenada, a dispersão omissão
     × comissão com a frente de Pareto, o padrão e o atual marcados; um
     clique num conjunto o ajusta ao vivo no gráfico e nos pinos; *Usar
     estes parâmetros* preenche a janela da ferramenta. **Quais parâmetros
     importam**: a correlação parcial de postos de cada parâmetro com o
     escore sobre os conjuntos, em barras. **O otimismo**: o escore do
     melhor conjunto também por validação cruzada (k partes dos pontos de
     calibração: escolhido em k−1, medido na que sobrou), para mostrar
     quanto a escolha se ajustou aos pontos; aviso com poucos pontos de
     mudança (abaixo de ~30).
  6. **Proveniência**: a calibração (os pontos, a semente, os escores do
     conjunto escolhido) entra no `provenance.json` da rodada que a usar e
     no histórico Python (o laço em zeit-cdts que refaz a busca); a
     ferramenta `tune_tool` no MCP.
- **Teste/comparação:** séries sintéticas com quebras conhecidas e ruído,
  em que a região boa dos parâmetros é conhecida (a busca tem de achá-la);
  a separação dos pontos (nenhum ponto de calibração entra na acurácia, os
  pesos dos estratos iguais); contra o mesmo laço em Python com o
  zeit-cdts, em resultado (os mesmos escores) e em tempo; autoteste da
  janela e um guia no site (calibrar o LandTrendr de Rondônia nos pontos
  do guia de validação).
- **Feito (2026-11-18, 1.20.0)**: 62a + 62b + 62c (o motor, a janela, o MCP,
  o histórico Python e o benchmark contra o zeit-cdts; o guia do site, `tune.html`, veio na 1.21.0).
  `janus-zeit/src/tune.rs` + `tune.json` (o manifesto do que se calibra:
  por ferramenta a saída que é a data, a faixa e a escala de cada parâmetro, os
  3-4 ligados por padrão) roda o núcleo raster do Zeit uma vez por conjunto em
  todos os pontos (uma linha de pixels), com o hipercubo latino, os escores
  (omissão, comissão, F1, F1 com data, datas a ± k anos, erro médio), a frente
  de Pareto, a PRCC e a validação cruzada do otimismo;
  `janus-validation/src/calibration.rs` guarda a separação no projeto
  (`Project.calibration`: fração, semente e ids, sorteio por estrato, a acurácia
  usa o resto com os mesmos pesos, `Prepared.calibration` conta os pontos).
  `tune_ui.rs`: *Tune on samples...* na janela da ferramenta; referência = os
  pontos de calibração do projeto (rótulo → mudança / sem mudança / fora, a
  partir da tradução do mapa de eventos; o ano da primeira mudança) ou uma camada
  vetorial com um campo de data (vazio = sem mudança); sem separação o projeto
  recusa (com o porquê) e há *Make a calibration split* (30%, semente); os
  pontos de acurácia são recusados; janela de anos, tolerância, N conjuntos,
  parâmetros com faixa editável (`TuneConfig::ranges`), ponderação por estratos;
  as séries lidas uma vez em resolução total (as bandas também), um conjunto
  cronometrado para a estimativa, a busca como tarefa (Tools > Tasks, cancelável);
  a tabela ordenada, a dispersão com a frente de Pareto, *Which parameters
  matter*, *Optimism* (e o aviso com menos de 30 mudanças); clicar num conjunto
  o põe nos parâmetros da ferramenta (o ajuste ao vivo refaz), *Use these
  parameters* o mantém e o `provenance.json` da rodada ganha `calibration`; o
  painel de acurácia diz quantos pontos calibram. Autoteste: estágios 355-364
  (`ui_test_tune.rs`).
  **62c.** A ferramenta MCP `tune_tool` (`mcp_tune.rs`): ferramenta, série,
  `reference` (um projeto de validação, só o corte de calibração, recusado sem
  ele com a mensagem de `calibration_points`, ou um arquivo vetorial com
  `field`), anos, tolerância, `k`, `n_sets`, `vary`, `ranges`, `params`, semente,
  threads (no máximo as do servidor); responde os conjuntos ordenados, a frente
  de Pareto, a PRCC, o otimismo, `few_changes` e o tempo, e grava `tune.json` e
  `tune.py`. O Python da busca (`janus-zeit/src/python/tune_script.rs`): o laço
  em zeit-cdts que lê a série de cada ponto como o script de um pino
  (`load_raster(..., pixel=)`), escreve os conjuntos por extenso (os valores
  sorteados, sem gerador), roda a chamada do Zeit uma vez por conjunto em todos
  os pontos (`zeit.landtrendr` + `extract_events`, `zeit.bfast`, `bfast_lite`,
  `bfast_monitor`, `ewmacd`), pontua com as definições do `tune.rs` e imprime a
  tabela e a diferença do F1 com data para a do Janus; *Copy Python* na janela, e
  a rodada que usa os parâmetros guardados leva `tune.py` na pasta (o histórico
  mostra a busca antes do script da rodada). Sem laço em Python: CCDC, S-CCD,
  CODED (ferramentas de bandas) e BEAST. Verificado rodando o script gerado no
  zeit-cdts: a diferença do F1 com data para o motor é 0 nas cinco ferramentas.
  Benchmark (`tools/bench_tune`, 300 pontos × 202 conjuntos, 4 threads dos dois
  lados): LandTrendr 0,16 s no Janus contra 1,23 s (threads) e 4,55 s (4
  processos) em Python; BFAST 11,8 s contra 12,7 s e 14,7 s; os seis escores de
  todos os conjuntos iguais bit a bit. O benchmark achou que o motor no binário
  de teste do `janus-zeit` (alocador do sistema) leva 33 s no BFAST, 2,8× o do
  binário do app (mimalloc, como a extensão do zeit-cdts). O guia do site
  (Rondônia) ficou para depois (feito: `tune.html`, 1.21.0). Roadmap: concluída (1.20.0).

### Cubo 3D: conhecer a série antes de analisar (fases 64–71, 2027-01-01)

Pedido e aprovado em 2027-01-01, depois de ver o cubo do HyperCoast
(https://github.com/opengeos/HyperCoast). Aba Analysis → Cube. Anos lado a lado é a vista a cortar se
alguma sobrar: a aba Seasonal já cobre parte dela.

**Objetivo:** uma aba para entender os dados antes de rodar BFAST, CCDC ou LandTrendr: onde há falhas, o que é sazonal, o que é anormal, quando mudou. O mesmo cubo serve para escolher a imagem e filtrar valores.

**O que muda em relação ao cubo recusado em outubro:** aquele era para olhar. Este é opaco e nítido (sem névoa de volume), cada vista responde a uma pergunta e cada gesto age no mapa, no gráfico e na barra de tempo.

#### Por que será mais rápido que o do HyperCoast
Ele monta o volume na memória com o PyVista, e os exemplos recortam pedaços pequenos da cena. Aqui:
- **Sem cópia dos dados:** a série exibida já está na GPU, uma camada por data. Um shader novo (WGSL) lê essa mesma textura, sem malha 3D.
- **Um só desenho para tudo:** cada pixel da tela percorre o cubo até o primeiro voxel visível. Corte, filtro e vistas só mudam o que é visível e a cor.
- **Pula o vazio:** mínimo e máximo por bloquinho de 8 × 8 × 4, calculados uma vez. Mexer no filtro não recalcula nada.
- **Sem chuvisco:** com muitas datas por pixel da tela, usa a média delas em vez de sortear uma.
- **Só redesenha quando algo muda,** com menos resolução durante o giro em placas fracas. Meta: 60 quadros/s em 1080p, a medir na fase 64.

#### Vistas (cada uma responde a uma pergunta)
- **Valores:** como é a série? O cubo nas cores do mapa.
- **Falhas:** onde e quando faltam dados? Só nuvem e nodata ficam sólidos; aparecem estações chuvosas, faixas de órbita e anos ruins.
- **Anomalia:** o que foge do normal? Cada pixel contra a própria média ou contra o mesmo mês dos outros anos. Uma seca vira uma camada; um salto de sensor, uma camada reta na cena toda.
- **Mudança:** onde caiu ou subiu de uma data para a outra? Com filtro, sobram só as quedas fortes.
- **Primeira vez:** quando cada pixel passou de um limite? Com classes, quando virou a classe escolhida? Uma superfície cuja altura é a data: a frente do desmatamento ou da queimada em relevo.
- **Anos lado a lado:** os anos se repetem? Um bloco por ano, alinhados por mês.
- **Cortina:** o que acontece ao longo de uma linha? O transecto do mapa como parede dentro do cubo.
- **Terreno:** o relevo afeta os valores? A imagem da data sobre o modelo de elevação, com exagero vertical ajustável. Ajuda a decidir se a correção topográfica é necessária.

#### Resumo da série
Um cartão ao lado do cubo: observações válidas por pixel, maior intervalo sem dados, regularidade das datas, força da sazonalidade, tendência e datas suspeitas. Clicar numa linha leva o cubo à vista que mostra aquilo. Ele avisa do que pode atrapalhar uma ferramenta (por exemplo, poucas datas para o CCDC), sem escolher o método pelo usuário.

#### Seleção
- **Imagem:** arrastar o plano de corte ou clicar numa camada muda a data ou banda em todo o Janus, e vice-versa, como em Dates.
- **Valores:** histograma com dois limites; o que fica fora some do cubo e escurece no mapa, com a % de voxels visíveis.
- **Lugar:** alças nas seis faces recortam o cubo, e o recorte pode virar ROI. Passar o mouse mostra pixel, data e valor e acende a curva no gráfico; clicar cria um pino.

#### Como se adapta
- **Datas sempre em passo igual,** com os anos marcados na altura. Como isso esconde os intervalos, um traço na lateral marca os longos.
- **Série longa:** bloco contínuo. **Poucas datas (2 a 12):** placas separadas.
- **Hiperespectral (EnMAP, EMIT, Tanager):** RGB no topo e altura em nm; bandas ruins viram um vão.
- **Multi e superespectral:** escolha entre "datas desta banda" e "bandas desta data".
- **Classes:** cores da legenda, e o filtro vira uma lista de classes. **Radar:** dB, com a faixa do mapa.
- **Vistas que não cabem nos dados** (Anos lado a lado com um ano só, Anomalia num espectro) ficam desabilitadas, com o motivo. Uma imagem de uma banda só abre apenas em Terreno.
- **Aparência:** altura automática, projeção sem distorção, sombra leve por face, tema claro e escuro.

#### Animação e figura
- **GIF, MP4 e WebM** pelo exportador que já existe: cubo girando, plano de corte subindo pelas datas, ou os dois. Também no Terreno.
- **PNG** da vista, com eixos e legenda.

#### Fases (cada uma testada antes da próxima)
- **64, protótipo:** bloco, câmera, cores e eixos, mais a vista Falhas, com três dados reais: NDVI longo, EMIT e Sentinel-2 com poucas datas. **Você olha e decide se continua.**
- **65, seleção:** plano de corte ligado à data, histograma e filtro, destaque no mapa.
- **66, vistas rápidas:** Anomalia pela média e Mudança (a média e o desvio de cada pixel já estão na GPU).
- **67, lugar:** recorte, ROI, pinos e Cortina; em área pequena, leitura em resolução total (antes, usa a visão reduzida do mapa).
- **68, adaptação:** placas, bandas de uma data, classes e radar, em três partes:
  - **68a:** placas para 2 a 12 datas, a lista de classes como filtro, dB no radar.
  - **68b, uso e cobertura do solo no tempo** (pedido do usuário em 2027-01-02: séries como 1985 a 2025): Mudança para classes (desde a data anterior ou desde a primeira, de uma classe para outra), a área por classe em cada data ao lado do bloco, e desde quando cada voxel é daquela classe.
  - **68c:** as bandas de uma data.
- **69, vistas de tempo e resumo:** Primeira vez, Anos lado a lado e o cartão.
- **70, Terreno:** elevação do Copernicus (o Janus já baixa) ou de um arquivo seu.
- **71, acabamento:** animações, PNG, janela separada, guia no site e autoteste.

**Testes:** imagem da GPU contra uma referência na CPU em cubos sintéticos com falha, queda e sazonalidade conhecidas; tempo por quadro e memória em cubos pequenos, médios e grandes.

**Fase 64, medido** (França, 677 × 680 × 575 datas, 1920 × 1080, RTX 3060, mediana em DX12 / Vulkan): Valores 4,3 / 1,4–1,8 ms girando e 15,8 / 5,1 ms parado; Falhas 4,8 / 2,7–3,4 ms e 19,7 / 10–12,5 ms; 32 MB a mais na GPU. O FXC (compilador do DX12) recusa indexar vetores por variável dentro do laço; trocar pelo DXC não mudou os tempos, então a diferença para o Vulkan não vem do compilador. No Windows fica o DX12: o Vulkan abre a janela 75 a 220 ms mais tarde. O Janus tem de rodar bem em notebooks com gráfico integrado e em MacBooks ARM: a qualidade se adapta ao tempo por quadro medido, e os tempos desta placa não bastam.

**Fase 64b, velocidade e aparência:** nunca mais de uma submissão na GPU; girando, a resolução cai até 1/4 por lado se o quadro passar de 12 ms; parado, a imagem é refinada em faixas, e os bloquinhos (agora 4 × 4 × 4) são feitos em fatias. DX12: Valores 16,6 → 9,8 ms parado e 4,2 → 3,0 girando; Falhas 20,8 → 14,5 e 4,9 → 3,9; no Vulkan, igual ou até 20% mais lento em Valores. Com uma placa 40 vezes mais lenta, simulada (`JANUS_CUBE_SLOWDOWN`), a imagem parada fica pronta em 2 a 5 s, sem travar a janela. Falta medir em gráfico integrado e em Mac.

**Fase 65, seleção:** a data (ou banda) do mapa aparece contornada no bloco, com uma etiqueta que se arrasta; clicar num voxel vai para a data dele, e "Cut at the date" corta o bloco ali. O filtro de valores é o destaque do mapa, com um histograma de todas as datas. Com muitas datas, esconder o que fica fora deixa um bloco maciço que não informa nada: acima de 60 posições o padrão é manter o bloco e pôr o resto no cinza do mapa ("Hide the others" troca), e as laterais mostram a proporção de valores dentro da faixa. DX12 / Vulkan: resto em cinza 10,5 / 6,2 ms parado (igual a Valores); cortado no meio 5,9 / 4,0; só os 5% mais altos, com o resto escondido, 27 / 17 ms, o caso mais caro. Os shaders compilam numa thread própria: abrir a aba não trava mais.

**Fase 66, vistas rápidas:** Anomaly tira de cada valor a média do mesmo mês nos outros anos (o padrão numa série datada de vários anos; veio da fase 69) ou a média do pixel; Change tira o valor de um ano antes ou o da data anterior (até 8 posições para trás). Filtro, histograma, corte e hover valem sobre a diferença, com botões para os 2% de cada ponta. Os lados do bloco mostram só a borda da imagem, e uma seca na cena toda ficava discreta neles: ao lado do bloco, um perfil mostra a média da cena em cada data (com o filtro, a parte dentro dele; em Gaps, a parte que falta), e clicar nele muda a data. Na série da França, conferida com o numpy em todos os pixels, a média da cena por data difere no máximo 0,0025 na anomalia e 0,0054 na mudança. A data mais baixa é 2022-08-13 nas duas; 2018 a 2020 não se destacam nem no cubo nem nos dados. DX12 / Vulkan, parado: Anomaly 14,6 / 7,0 ms, Change 19,1 / 7,1; só os 2% de maior queda, com o resto escondido, 153 / 33 ms, desenhado em pedaços de até 26 ms. 53 MB a mais na GPU, 22 deles das médias mensais. No painel encaixado com fonte 22 o perfil não cabe.

**Fase 67a, recorte, ROI e pinos:** "Crop" põe uma alça em cada face, e arrastá-la tira colunas, linhas ou datas; o menu do botão direito num voxel também corta dali para cima ou para baixo, vai para a data e cria o pino. "From ROI" recorta no retângulo da ROI e "To ROI" faz o contrário (só o terreno: a ROI continua com todas as datas); depois disso uma não segue a outra. Com "Fill" o pedaço vira um bloco que ocupa o espaço todo; sem ele, fica no lugar, com o contorno do bloco inteiro. Histograma, perfil no tempo e as porcentagens de falhas passam a ser da área recortada; a escala de cores não muda, para comparar. Os pinos do mapa aparecem no topo e descem pela face em que estão. As alças das faces de trás ficam apagadas, e somem as do eixo que aponta para quem olha. Uma alça presa e parada não conta como movimento: a imagem é refinada enquanto se decide. DX12, a metade central da imagem: 2,1 ms parado e 1,0 ms girando; os casos sem recorte ficaram como antes.

**Fase 67b, Cortina:** "Curtain" troca o bloco pelo transecto do mapa em pé dentro dele: uma parede com a linha na horizontal e o tempo na vertical. Valores, Falhas, Anomalia e Mudança valem nela, com filtro, corte e recorte. No chão fica a imagem da data do mapa, mais escura, com a linha e as pontas A e B como no mapa (de cima, a parede some e fica só a linha), e um traço branco marca a data na parede. Clicar na parede vai para a data; clicar no chão não muda nada. Cada trecho da linha é um plano, sem degraus; uma linha com mais de 64 trechos é simplificada. Desenhar o transecto com o cubo aberto deixa o cubo na frente. DX12, linha diagonal na série da França: 1,5 ms parado e 0,8 ms girando (o bloco inteiro: 11 ms parado). Uma linha de noroeste a sudeste fica de quina na vista isométrica: é preciso girar. Com o filtro muito estreito e o resto escondido, sobram pontos difíceis de ver; desmarcar "Hide the others" resolve.

**Fase 67c, resolução total:** "Full resolution", entre os controles do recorte, lê dos arquivos as colunas e linhas recortadas, todas as datas, um voxel por pixel. O bloco continua o da imagem reduzida enquanto lê e troca de uma vez quando os valores e as estatísticas estão prontos; as datas do recorte ficam, as cores continuam as do mapa. "Whole", "From ROI", outra série ou o próprio botão voltam à imagem reduzida, com o mesmo recorte. A janela ocupa no máximo 256 MB na GPU (ou o orçamento da imagem reduzida, se for menor), contando as estatísticas: 575 datas dão cerca de 340 x 340 pixels, 20 datas cerca de 1400 x 1400; acima disso o botão fica desabilitado e diz o tamanho que cabe. Leitura, com o cache do sistema provavelmente quente: 160 x 160 x 575 em 0,7 a 1,0 s; 195 x 195 x 224 (EnMAP) em 0,1 a 0,2 s; 142 x 142 x 125 de um arquivo intercalado por pixel em 0,5 s. Ao juntar com a main, ligar a leitura de todas as bandas de uma vez (EMIT, Tanager) em `start_window`.

**Fase 68a, o cubo se adapta aos dados:** com 2 a 12 datas aparece "Plates": cada data é uma placa separada das outras. Até 8 datas vêm ligadas; com 6 ainda se reconhece a imagem de cada uma, com 12 só a de cima aparece inteira e vê-se a variação, não cada imagem. Com a Cortina as datas ficam juntas. Com classes, o histograma dá lugar à lista delas: a mesma visibilidade da legenda e do mapa, a parte de cada uma nos voxels do bloco, e um clique no nome deixa só aquela. Conferido numa série sintética de uso do solo, 41 anos e 30 classes: mostrando só o pasto, vê-se a frente dele avançar sobre a floresta ano a ano. Nenhum caminho do cubo tira média de códigos de classe (há teste). Radar: "dB" escrito nos valores, e o perfil da cena deixa de medir a partir do zero quando tudo é negativo. DX12, 12 datas, 1920 x 1080: placas 13,7 ms paradas e 3,7 girando, o bloco 5,2 e 1,5. Como no modo Anomaly do mapa, a anomalia do radar usa a média dos dB.

**Fase 68b, uso e cobertura do solo no tempo:** Change vale também para classes, de dois modos. Desde a data anterior (a última válida, até 8 posições para trás), cada mudança é um ponto do bloco na cor da classe nova: uma frente de desmatamento vira uma superfície inclinada, em que a altura é o ano. Desde a primeira data do bloco, o que aparece é o volume já convertido. From e To escolhem de que classe para qual; as três mudanças mais comuns são botões, com a parte de cada uma no total das mudanças, e embaixo fica a porcentagem de pixels que mudaram ao menos uma vez. O resto começa escondido (em cinza, só as faces de fora do bloco aparecem e as mudanças de dentro somem). Ao lado do bloco, no lugar do perfil temporal, a área por classe em cada data, ou a área que mudou; clicar nela leva à data. A dica do voxel diz desde quando ele é daquela classe e o que era antes. Com classes, os controles e a lista ficam sempre ao lado do bloco, porque a lista é comprida. Conferido com numpy numa série sintética de 41 anos e 30 classes (1985 a 2025): contagens, porcentagens e transições iguais. Na RTX 3060, 19 ms parado e 5 ms girando com o resto escondido. Falta ver um MapBiomas real, com mudança salpicada, e medir em vídeo integrado.

**Fase 69a, Primeira vez:** "First time only", junto do filtro e da lista de classes, deixa de cada pixel só a primeira data em que a condição vale: um valor ou anomalia dentro do filtro, uma classe mostrada, uma mudança. A altura e a cor são a data, e de cima vira um mapa de "quando" (em que ano virou pasto), com a escala de datas ao lado. Em cinza, o que já era assim na primeira data do pixel. O texto dá a porcentagem dos pixels e a data mediana. "For N dates in a row" exige que a condição dure N datas válidas (1 por padrão em classes, 2 em números); numa mudança de classe, as duas classes têm de durar N datas, e assim um ano mal classificado não conta nem na ida nem na volta. Em classes responde muito bem. No EVI da França uma data ruidosa decidia o pixel: com N maior sobram manchas coerentes, mas ali o mapa de cima ajuda mais que o bloco. Conferido com numpy. O mapa é calculado na CPU, 0,3 a 0,7 s em 677 x 680 x 575; desenho 22 ms parado e 6 girando. Também corrigido: escolher From, To ou "Hide the others" só redesenhava o bloco ao mexer a câmera.

**Anos lado a lado** saiu da fase 69: a aba Seasonal já sobrepõe os anos e tem o mapa de calor de ano por mês.

**Fase 69b, Resumo da série:** "Summary", no canto do bloco, abre um cartão sobre a área e as datas mostradas, e cada linha leva à vista que a mostra. Em valores: datas e o maior intervalo sem nenhuma, parte dos valores que existe e a pior data, o maior trecho sem dados de cada pixel, quanto a estação do ano explica, a tendência (triagem, não teste) e as datas que destoam das outras. Em classes: quanto mudou e em quê, quantas mudanças se desfazem na data seguinte (sinal de erro de classificação) e as datas suspeitas. Linha que não diz nada não aparece. França: 94,7% dos valores existem, a estação explica 45,4% da variância, 46% dos pixels sobem e 9,7% descem, nenhuma data suspeita. Na série sintética de uso do solo com 2% de pixels errados por ano, 28,8% das mudanças se desfazem na data seguinte. Conferido com numpy; 0,4 s na França e 0,8 s no uso do solo. Num painel baixo ou com fonte grande o cartão vai para a coluna dos controles e é preciso rolar.

**Fase 68c, as bandas de uma imagem em placas:** um stack (as bandas nomeadas de uma imagem) abre na aba Cube, a primeira banda em cima, cada uma na faixa que o mapa dá a ela, em placas até 12 bandas. Serve para uma pergunta só: que bandas têm buracos, faixas, nuvens ou bordas que as outras não têm, e quais se parecem. Só Values e Gaps; sem anomalia, mudança, primeira vez, resumo, filtro por valor nem escala de cores (as unidades são diferentes; a ponta do mouse diz o valor e a faixa da banda). A mesma faixa por fatia faz o cubo respeitar o "Per-date range" das séries.

**Fase 70, Terreno:** aba própria em Analysis: a imagem do mapa (valores, classes ou composição) sobre um modelo de elevação, de um arquivo ou do Copernicus (GLO-30, ou GLO-90 onde o pixel passa de 75 m ou a área de 4 graus quadrados). Nada é baixado sem clicar; o aviso da licença fica na tela. Câmera e mouse do cubo; exagero vertical automático (o relevo com 15% do lado menor, até 50x) ou à mão, e uma sombra leve que se desliga. Na ponta do mouse, elevação, inclinação e orientação; os pinos do mapa aparecem sobre a superfície e podem ser postos ali. Ao lado, o valor médio por orientação da encosta e o R2 com a elevação, ou a classe mais comum em cada faixa de altitude: é o que diz se o relevo está nos dados antes de uma correção topográfica. Na França (MODIS, 1º de janeiro de 2001), EVI de 0,36 nas encostas ao sul e 0,23 ao norte, mas com só 109 a 199 pixels por orientação, porque a área é quase plana; ali o relevo mal se vê sob o ruído do EVI. Com classes lê-se bem. RTX 3060, 1920 x 1080: 0,8 ms parado e 0,4 girando. Falta ver com uma série real em área montanhosa, em vídeo integrado e no Linux.

**Fase 71a, Exportar o cubo e o Terreno:** "Export", ao lado de "Own window", grava a vista como está: PNG, ou animação GIF, MP4 e WebM (os dois últimos com ffmpeg) com o bloco girando, com as datas (o corte sobe e, em classes, vê-se a floresta virar pasto ano a ano) ou os dois. Tamanho da tela (1x ou 2x), 1280 x 720, 1920 x 1080 ou 1080 x 1080; fundo escuro ou branco; a escala de cores ou as classes numa coluna ao lado, a data grande e o nome da camada em cima, e o texto cresce com o tamanho da imagem. Os quadros saem do mesmo desenho da GPU da tela, um envio de cada vez. RTX 3060, 120 quadros de 1280 x 720 em GIF: 4,3 s no EVI da França e 2,3 s no uso do solo. O GIF de um bloco ruidoso fica grande (34 MB no EVI). Falta ver o WebM, em vídeo integrado e no Linux.

**O cubo abre em 1,2 s, não em 13 s:** o compilador do Direct3D 12 (FXC) copia cada função em cada chamada, e o shader único, com todas as vistas, levava 12 s a cada início do programa. Agora cada vista tem o seu pipeline (constantes `override` do WGSL), de 0,3 a 1,7 s: o da primeira vista é compilado enquanto as datas são lidas e os outros depois, um de cada vez, em segundo plano. Uma vista nova no shader entra como constante, não como `if` sobre um uniforme. `JANUS_CUBE_TRACE=1` escreve quando cada passo termina; `the_time_to_compile` (janus-gpu, `--ignored`) mede cada pipeline.

**Riscos:** o bloco pode ficar bonito e pouco útil (por isso a parada na 64); vistas demais confundem (cada uma só entra se responder à pergunta nos dados reais); cubo muito filtrado exige mais da GPU; o número de datas segue o limite de camadas da placa.

### Produto
- ~~"Atualizar Zeit" dentro do app (baixa a wheel nova para o runtime privado).~~ — deixou de valer: o
  `zeit-core` é ligado no executável.
- ~~Ferramentas de IA do Zeit como download opcional (PyTorch é pesado).~~ — deixou de valer: as redes são
  em Rust (`janus-ml`, fases 34–38).
- ~~Releases no GitHub com o instalador anexado.~~ — feito.
- ~~Linux (os stubs de `platform.cpp` existem; falta testar).~~ — feito na 0.10.0.
- Escala de interface (DPI) para telas 4K: o tamanho da fonte já é ajustável
  (0.25.0). **Feito (2026-11-01, sem versão): as larguras fixas dos widgets**
  crescem com a fonte (`fit.rs`: proporcional à fonte padrão, 13 px igual a
  antes), o espaçamento do egui também (ícones, combos, campos, sliders), e
  textos longos são cortados com o inteiro no hover. Verificado por uma
  auditoria (`--shots layout IN OUT`, `layout_audit.rs`: um plugin do egui que
  acha texto cortado, fora da moldura, sobre outro texto ou em fonte fixa
  pequena) em 71 lugares (painéis, janelas, ferramentas, abas, menus, paleta)
  a 10, 13, 16, 20, 24 e 28 px, nas duas interfaces: de 585 achados para ~40,
  quase todos textos cortados de propósito (com hover).

### Atalhos de teclado (revisão e ideias)

Revisão completa do sistema de keybindings atual e propostas de correções e
novos atalhos para uso diário, sem sobrecarregar combinações globais.

**Feito (1.34.0)**: os itens 1 a 4 abaixo (a camada ligada ao despacho, ao Settings e à ajuda, as
correções e os atalhos novos). Falta, do item 2, o aviso do `Shift+E` no modo por ano e o sinal de que o
teclado é da interpretação. O texto abaixo é a revisão como foi escrita.

#### 1. Pré-requisito estrutural (`keybindings.rs`)
- `crates/janus-app/src/keybindings.rs` já modela 59 ações, escopos (`Global`,
  `Workspace`, `Interpretation`), detecção de conflitos, serialização em INI e
  exibição `Cmd+` no macOS, mas ainda não está conectado ao despacho real de
  eventos nem à UI de Settings / modal Help (`app.rs:713-760`), que hoje omite
  mais de uma dúzia de atalhos e usa `"Ctrl+"` hardcoded. Conectar essa camada
  primeiro resolve várias inconsistências de uma vez.

#### 2. Melhorias e correções nos keybindings existentes
- **Corrigir bug de escopo em `Ctrl+S` (Save project) e `Ctrl+J` (Toggle
  Exports)**: hoje estão dentro de `export_shortcuts()`
  (`export_map.rs:1179-1182`), que só executa quando `self.session.is_some()`
  (`app.rs:2134`) e nenhum diálogo de export está aberto. Precisam ser
  verdadeiramente globais.
- **Liberar `Ctrl+Shift+S` para Save Project As**: hoje `Ctrl+Shift+S` é
  `SaveRunOutputs` (`export_map.rs:1173-1177`), quebrando a convenção universal
  de *Save As*. Mover `SaveRunOutputs` para `Ctrl+Alt+S` ou apenas Command
  Palette.
- **Enxugar os 6 atalhos globais de Export (`Ctrl+E`,
  `Ctrl+Shift+E/V/M/A/S`)**: manter `Ctrl+E` (PNG) e `Ctrl+Shift+E` (GeoTIFF
  values); reavaliar `Ctrl+Shift+V/M/A/S` para não desperdiçar combinações
  globais nobres (podem ficar na Command Palette ou sem default, customizáveis
  pelo usuário).
- **Remover ou reaproveitar `Ctrl+L` como alias duplicado de `OpenFiles`**:
  `Ctrl+O` já cobre abrir arquivos (`app.rs:2084-2086`); `Ctrl+L` fica livre
  para algo mais útil (ex.: URL/location, STAC ou foco em Layers).
- **Adicionar guarda `modifiers.is_none()` nos atalhos de tecla simples em
  `app.rs:2147-2155`**: `Left`, `Right`, `Home`, `End`, `[`, `]`, `Space` hoje
  não checam ausência de modificadores, podendo disparar indevidamente com
  `Shift+Space`, `Alt+Left`, `Ctrl+Home`, etc.
- **Revisar/esclarecer `Del`/`Ctrl+D` (Remove layer) vs `Del` (Remove pin)**:
  `Ctrl+D` segue convenção do QGIS (ok se intencional, mas em outros apps é
  *Duplicate/Deselect*), e `Del` contextual (camada quando `Layers` está focado
  vs último pin quando o ponteiro está no mapa) precisa de indicação visual
  clara de foco.
- **Manter `Space` (toggle visibilidade) e `P` (play/pause)**: manter `Space`
  para *blink* de camadas (padrão QGIS, ótima ergonomia com `Up/Down` e `Tab`),
  deixando bem claro na ajuda que Play/Pause é `P`.
- **Interpretação (`labels.rs`)**: manter o conjunto atual (`1..9`, `0`,
  `Q/W/E`, `N/Shift+N`, `O`, `D/Shift+D`, `Tab/Shift+Tab`), apenas dar feedback
  claro quando `Shift+E` (add event) não se aplica no modo `by_year`
  (`labels.rs:536`) e sinalizar visualmente quando o escopo de Interpretação
  está capturando o teclado.
- **Separar `shortcut` de `keywords` em `palette.rs`**: hoje alguns itens
  colocam palavras-chave de busca (ex.: `"GeoPackage GeoJSON"` em
  `palette.rs:279`) no mesmo campo usado para exibir atalhos.

#### 3. Novos keybindings recomendados (que fazem sentido hoje)
- **Alto impacto diário (essenciais)**:
  - **Ajuda / Cheatsheet de atalhos**: `?` (fora de campos de texto) e `F1`
    (`Help → Shortcuts and usage`, `app.rs:2490-2506`).
  - **Stretch to visible area**: `A` (Auto-stretch) ou `V` (Visible stretch) no
    `Workspace` (`panels.rs:646`, `display.rs:826`, `palette.rs:414`).
  - **Zoom no mapa por teclado**: `+`/`=` e `-` para zoom in/out; `Shift+F`
    para *Zoom to active layer* (`contents.rs:670`, par natural de `F` = Fit
    map); opcionalmente `1` ou `Ctrl+0` para *Zoom 1:1* (resolução nativa do
    pixel) caso implementado.
  - **Projeto**: `Ctrl+N` (*New Project*) e `Ctrl+Shift+S` (*Save Project As*,
    `project.rs:717-735`).
  - **Solo Layer (isolar camada)**: `Shift+Space` (`contents.rs:471`, par
    natural de `Space`).
  - **Limpar todos os Pins**: `Shift+Backspace` / `Shift+Del` sobre o mapa
    (`chart.rs:1416`, `values.rs:414`, par de `Del`/`Backspace` que remove o
    último pin).
- **Bons ganhos para workflows frequentes do Janus**:
  - **Salto temporal maior (±1 ano ou ±10 cenas)**: `Shift+Left` / `Shift+Right`
    e `Shift+[` / `Shift+]`.
  - **Toggle de painéis laterais / Modo Foco (Zen)**: `Ctrl+B` (ou `Ctrl+\`)
    para maximizar o mapa rapidamente.
  - **Reordenar camadas no teclado**: `Alt+Up` / `Alt+Down` quando `Layers`
    está focado (`contents.rs:1476-1482`).
  - **Propriedades da camada (`Alt+Enter`) e Copiar/Colar Estilo (`Ctrl+Alt+C`
    / `Ctrl+Alt+V`)**: (`contents.rs:45, 481-484`, `palette.rs:395`).
  - **Ferramentas frequentes**: Raster Calculator (`Ctrl+Shift+C` ou `Alt+C`) e
    STAC Catalog Search (`Ctrl+Shift+F`).
  - **Na Interpretação (`Scope::Interpretation`)**: centralizar/dar zoom no
    ponto atual (`Z` ou `F`) e alternar painel de Chips (`H` ou `C`,
    complementando `G` do subgrid 3×3 em `chips.rs:756-759`).

#### 4. O que NÃO colocar como atalho padrão (deixar na Command Palette `Ctrl+K` / customizável)
- Ferramentas de processamento menos frequentes ou setup pontual (*Build
  Series*, *Build VRT*, *Regularize*, *Speckle*, *Harmonize*, *Warp*, *FORCE
  ARD/TSA*, *Classification/ML*, *Field Delineation*, *CHIRPS*, *Web Layer*,
  *Sampling Design*, *Check for Updates*, *About*).
- Deixar como ações sem default (`[]`) disponíveis para customização nas
  Configurações quando `keybindings.rs` for conectado, evitando conflitos e
  sobrecarga cognitiva.

## Histórico

### 0.39.0 — Cache em disco com budget automático
- Pedido em 2026-10-20: até aqui os overviews tinham um limite fixo de 20 GB
  (só aplicado na abertura, sem aparecer em lugar nenhum) e os caches em
  resolução total um budget próprio de 64 GB; nenhum olhava o disco, e num
  SSD pequeno ou quase cheio os padrões podiam enchê-lo.
- Um budget só para os dois tipos (`src/disk_cache.*`), tirado do disco que
  guarda a pasta de cache: **automático** por padrão, um décimo do disco,
  de 8 a 256 GB (um SSD de 256 GB: ~25 GB; um disco de 4 TB: 256 GB), ou
  definido à mão em Settings (8 a 2048 GB).
- Uma reserva de um décimo do disco (10 a 100 GB) fica sempre livre: quando
  o disco enche, o budget encolhe e saem primeiro as séries abertas há mais
  tempo; os caches das séries abertas (agora também os overviews) nunca são
  apagados. Um overview lido do cache conta como aberto.
- Checado na abertura, antes de gravar cada arquivo de cache, ao fechar uma
  série e a cada minuto (a cada 2 s com Settings ou Performance abertos).
  Um build em resolução total que não cabe não começa (o painel diz o
  motivo: o budget ou o espaço livre); um que está rodando quando o disco
  enche para (**Resume** quando houver espaço); um overview que não cabe é
  montado só em memória, sem ser salvo.
- Settings: automático ou à mão, o tamanho agora e por quê, quanto cada tipo
  ocupa; painel Performance: seção *Disk cache*. Um `FullResBudgetGB` mudado
  à mão é mantido; o padrão antigo (64 GB) vira automático.
- Por que não na instalação: o espaço livre muda com o tempo, e no macOS e
  no Linux não há um passo de instalação; `fs::space` custa microssegundos,
  dá para checar sempre.
- Um budget só, em vez de uma fração fixa para cada tipo: quem não usa o
  cache em resolução total não perde espaço de overviews.
- Os tiles do basemap seguem com o limite do GDAL (512 MB).

### 0.38.0 — O símbolo novo: rewind | forward
- O olho bitemporal sai e entra o símbolo de transporte: dois triângulos
  vazados num eixo vertical, o passado mais alto à esquerda, o futuro mais
  baixo à direita, com o traço, as pontas e a cor única do nome JANUS.
- Em tudo: o ícone do programa (`janus.exe`, a janela, o instalador, os
  atalhos e o menu de contexto do Windows), o `.icns` do macOS, o `.png` do
  Linux, o site (favicon, navegação, capa) e o README.
  `tools/generate_brand.py` desenha tudo a partir de um só lugar; o olho
  fica guardado em `branding/arquivo/olho/`.

### 0.37.0 — Fases 29 a 32: validação (amostra estratificada, acurácia e área)
- Pedidas em 2026-10-14 (decisões em "Validação: amostra estratificada e
  acurácia"): menu **Validation**, painel **Validation** (abas Design,
  Accuracy, Maps, Interpreters, Report) e painel **Chips**.
- **Fase 29, desenho amostral**: estratos de qualquer camada (um resultado do
  Zeit, uma camada numa data, um arquivo) lida como classes, intervalos ou
  eventos (com períodos), ou da concordância de vários mapas ("mudança em k
  de M"), com estrato de borda e limite pela ROI ou por polígonos; uma
  passada em resolução total em segundo plano, o raster dos estratos aberto
  como camada (nomes e cores no próprio GeoTIFF). Tamanho pela eq. 13 ou
  dado, alocação proporcional, igual, Neyman ou à mão, mínimo por estrato,
  acurácia esperada por estrato e os erros esperados (EP global e de cada
  estrato, IC da área de mudança). Sorteio com semente (SplitMix64 + Floyd,
  igual em todas as plataformas), mais pontos num estrato depois. Projeto num
  GeoPackage (`samples`, `labels`, `strata`, `project`) + `<nome>_strata.tif`;
  arrastar um projeto para a janela (ou `jn serie projeto.gpkg`) abre o
  projeto, não as tabelas como camadas.
- **Fase 30, acurácia ao vivo**: tradução rótulo → classe por mapa
  (adivinhada pelos nomes), matriz em pontos e em proporção de área (clique
  numa célula: os seus pontos no painel Interpretation), acurácias global, do
  usuário e do produtor e áreas mapeada e ajustada ± IC (gráfico), o IC ao
  longo da rotulagem, os pontos por estrato. *Copy Python* com
  `zeit.accuracy` (o GeoPackage lido pelo `sqlite3`: o runtime não tem
  `pyogrio`/`fiona`), relatório HTML (figuras em SVG, parágrafo de métodos,
  referências) + um CSV por tabela.
- **Fase 31, interpretação**: modo cego, o quadrado do pixel no mapa,
  confiança (`Shift+1-3`), outros eventos (`E`), "não sei dizer" (rótulo
  traduzido para "fora"), *Mine to do*, filtros; chips de todas as datas (ou
  um por ano) em volta do ponto, lidos antes para os próximos pontos; vários
  intérpretes (nome em Settings), concordância e kappa por par, adjudicação
  das discordâncias, cópia para um intérprete e junção dos rótulos (o mais
  novo fica).
- **Fase 32, comparação**: qualquer número de mapas avaliados com a mesma
  amostra (estimadores de Stehman), tabela com global, usuário e produtor da
  mudança e área de mudança; acurácia das datas (± k anos, histograma) e
  área de mudança por ano ± IC a partir das datas da referência.
- **Medido** (`--measure-validation`, Core i5-13600K, 20 threads, GeoTIFFs DEFLATE
  em SSD): classes de 15000 × 15000 (225 Mpx) com borda de 1 px, estratos em
  2,3 s, áreas mapeadas 0,9 s, recontagem 0,5 s, 1000 pontos sorteados em
  0,16 s, o mapa nos pontos em 30 ms; anos de 10000 × 10000 em 1,0 s. Os
  estimadores: 0,7 ms para 5000 pontos e 10 classes, refeitos só quando um
  rótulo ou uma tradução muda.
- **Autotestes**: `--selftest-validation` (sem janela, também na CI): o
  exemplo de Olofsson et al. (2014) (global 0,947 ± 0,018, desmatamento
  21 158 ± 6 158 ha: os números do Zeit e do artigo), seis desenhos contra o
  `zeit.sampling_design`, estratos com borda, limite e faixas de 7 linhas
  contra uma contagem pixel a pixel (inclusive um segundo mapa em outra
  grade), o sorteio, o projeto escrito e lido, e as estimativas de um
  projeto rotulado contra `zeit.accuracy` rodado nos seus arquivos (eventos
  em períodos, eventos, classes em outra grade). `--selftest-ui` 170–179: o
  fluxo inteiro sobre D (estratos conferidos, sorteio, rotulagem, releitura
  do GeoPackage, segundo intérprete, adjudicação, segundo mapa, todas as
  abas, chips, relatório); passa também em Debug com os asserts do ImGui.
- Achado no caminho: `j.value("x", ...).items()` num `for` itera um
  temporário já destruído (os nomes das classes sumiam ao reabrir o projeto).
- Dados para testar à mão em `C:\Users\eduar\Documents\dev\data\janus_validation`
  (série de NDVI sintética com desmatamento, degradação e regeneração, mapas
  "estilo LandTrendr" e "estilo CCDC", cobertura da terra, a verdade e três
  projetos, um deles com dois intérpretes).

### 0.36.0 — Fases 25 a 28: COGs remotos, NetCDF/Zarr, estação e composição, transecto em polilinha
- Pedidas em 2026-10-14 (decisões em "Nuvem, clima, estação e transectos").
- **Fase 25, COGs remotos**: File → Open URL (`Ctrl+U`; *Add layer: URL...*),
  uma URL por linha (várias = série), e a linha de comando
  (`jn https://.../B04.tif`). Testado com os COGs públicos do Sentinel-2 da
  Element 84 na AWS, por `https://` e `s3://` misturados: 6 datas de 10980 ×
  10980 abertas em 2,7 s, o overview de 4 datas na tela em menos de 25 s, a
  série do pixel central (bloco de 1024 × 1024 de cada data) em ~6 s. O
  painel Performance mostra "remote (HTTP range requests)".
- **Fase 26, NetCDF / Zarr**: um arquivo de várias variáveis pergunta qual
  (nome, forma, `long_name` e unidade); uma só abre direto. Tempo CF e
  calendários; dados horários com hora no rótulo (granularidade nova);
  dimensões além do tempo como níveis; painel Display → Variable e nível
  (reabrem a camada no lugar, como a banda; o nome da camada vira "arquivo
  variável"). Zarr v2 e v3 (pasta `.zarr`). Plugins do GDAL no build, no
  instalador, nos pacotes de Linux/macOS e na CI (`libgdal-netcdf`,
  `libgdal-hdf5`; o Linux e o macOS não foram testados nesta versão).
- **Fase 27, estação e composição**: Display → Season (presets por meses, dois
  controles de dia do ano, estação que atravessa o ano novo) e o modo
  *Temporal composite*. As setas e o Play pulam as datas fora da estação; com
  a composição do ano da data, andam de ano em ano. Mapas lado a lado, PNG e
  animação mostram a composição com o seu título.
- **Fase 28, transecto**: `T` e cliques (duplo clique ou `Enter` termina,
  `Backspace` desfaz), Alt + clique numa linha vetorial; distância acumulada,
  dobras tracejadas no painel, o cursor do mapa projetado na polilinha.
- `jn --describe IN` (desenvolvimento): como a entrada abre, sem janela
  (datas, grade, CRS, variáveis, a série do pixel central).
- Autotestes: `--selftest-ui` confere a composição (5 redutores × 3 janelas) e
  a estação contra a CPU, a polilinha (distâncias, 101 amostras fora da camada
  sem dado, valores exatos) e a linha vetorial; no fim abre `H/clim.nc` (novo
  no `make_selftest_data.py`: duas variáveis, calendário noleap, dois níveis),
  escolhe a variável, troca o nível e a variável no lugar e abre o diálogo
  Open URL. O OpenGL foi testado; o shader Metal (mesma lógica) não foi
  compilado nesta máquina.

### 0.35.1 — A mesma transparência em todos os painéis
- Relatado em 2026-10-14: na 0.35.0 só a janela Settings ficava transparente
  como pedido. Os fundos translúcidos se somavam: sob os painéis encaixados há
  a janela que hospeda o dock space (cobre a janela toda e desenha o próprio
  fundo) e a cor de limpeza, também translúcidas; no gráfico, o fundo do
  ImPlot por cima do painel. Medido na tela com o tema Matrix (fundos pretos:
  o brilho com o Janus sobre o do desktop dá 1 − alfa), com os painéis a 40%:
  Display 0,78, Statistics 0,83, gráfico 0,92, área vazia do mapa 0,61.
- Agora o fundo de cada painel é a única camada translúcida sobre o desktop:
  com transparência, a janela do dock space não desenha fundo, a cor de
  limpeza e a área vazia do mapa ficam com alfa 0 (aparece o fundo do painel
  do mapa) e os gráficos não têm fundo próprio. Os painéis destacados em
  janelas do sistema: o backend OpenGL do ImGui as limpava em preto opaco;
  agora são limpas transparentes (o Metal já limpava com alfa 0). Medido de
  novo, todos entre 0,39 e 0,41.

### 0.35.0 — Tema Matrix e transparência
- Pedidos em 2026-10-14: um tema "matrix" verde e preto, e janelas
  transparentes, com um nível de transparência, para ver o fundo.
- **Matrix**: verde fosforescente (#00FF41) sobre preto, controles em verdes
  escuros com contorno, gráficos pretos com grade verde; a fonte padrão já é
  monoespaçada. Contraste conferido como o dos outros temas (texto 6,2:1,
  séries do gráfico 6,3:1, cabeçalhos de tabela 5,6:1).
- **Duas transparências** (Settings), para os dois sentidos do pedido:
  - o **fundo dos painéis** (10–100%): a janela é criada com framebuffer com
    alfa (`GLFW_TRANSPARENT_FRAMEBUFFER`; no Metal, camada não opaca), que o
    sistema compõe pré-multiplicado; os fundos de painéis, menus, abas e a
    área vazia do mapa tomam o alfa (campos e botões parte dele, os popups
    pouco), a cor de limpeza vai pré-multiplicada; texto, linhas, controles
    e os dados do mapa ficam opacos. Opaco como antes enquanto tudo é
    desenhado opaco (100%). O contraste é julgado nas cores opacas do tema:
    o que fica atrás da janela é desconhecido;
  - a **janela inteira** (20–100%, `glfwSetWindowOpacity`), texto e mapa
    inclusive, como a transparência do sistema; nos painéis destacados também.
- Conferido na tela (Windows 11): com os painéis a 40% a área de trabalho e
  as janelas de trás aparecem pelos painéis e pela área vazia do mapa.
- Autoteste: o tema no laço de contraste; com os painéis a 40%, alfa do fundo
  0,40 e do texto 1, contraste igual ao opaco, cor de limpeza pré-multiplicada,
  área vazia do mapa com alfa 102 e dados 255; a opacidade da janela chega à
  janela do sistema (0,60).

### 0.34.0 — Fases 23 e 24: RGB de três bandas, modelos do BFAST, CCDC sintético, Copy Python
- Pedidas em 2026-10-14, logo depois da 0.33.0 (feitas em sequência: um
  worktree partiria do commit antes da 0.33.0, que ainda não estava commitada).
- **Composição RGB** (fase 23) em séries com várias bandas por arquivo
  (Landsat, Sentinel-2): três bandas de cada data como RGB no lugar da
  grandeza da série, que o cubo, o gráfico, o cursor e as ferramentas
  continuam mostrando. Não é um modo novo dos shaders: como os embeddings, uma
  imagem RGBA por data, lida em segundo plano no tamanho do overview (a data
  mostrada primeiro, depois as dos painéis; LRU de 256 MB na GPU) e, na camada
  ativa com zoom além do overview, a janela visível de novo na resolução da
  tela, desenhada pixel a pixel (vizinho mais próximo, como o cubo).
  Predefinições pela função das bandas (os nomes, ou o que se mapeou numa
  ferramenta multibanda) ou pelo comprimento de onda: cor verdadeira, falsa-cor
  infravermelho, SWIR, agricultura, terra/água. O realce (2–98% de cada banda)
  sai da primeira imagem e vale para todas as datas: elas se comparam e tocam
  como filme; arrastável, ou *Stretch to this image*. Data do mapa ou fixa.
  Aparece nos painéis de mapa, na cortina, nos PNG e nas animações (que
  esperam a imagem de cada data).
- **Modelo do BFAST no gráfico** (fase 24): o Zeit devolve as quebras, não os
  modelos; a ponte os ajusta de novo por mínimos quadrados no eixo regular do
  Zeit (início + índice / frequência, como o `ts` do R): BFAST = tendência
  linear por partes (entre quebras de tendência) + harmônicos por partes (entre
  quebras de sazonalidade), juntos; BFAST Lite = tendência + harmônicos
  refeitos entre as quebras; BFAST Monitor = o modelo da história e,
  mais claro, a projeção no período monitorado. A tendência sozinha vai mais
  clara por baixo (overlays com `weight` e `alpha`). Medido numa série mensal
  sintética com uma queda em 2014,5: quebra achada no lugar e R² 0,986 (BFAST e
  Lite), 0,71 no Monitor (a projeção não acompanha a queda, que é o que ele
  detecta). O autoteste do Zeit confere que o modelo passa pelas datas da série
  (R² > 0; numa série Landsat em que o BFAST não acha a quebra, 0,23).
- **Imagem sintética do CCDC**: ferramenta própria (`ccdc_synthetic`), roda o
  CCDC e avalia em cada pixel o segmento que cobre a data (antes do primeiro, o
  primeiro; depois do último, o último), em todas as bandas nas unidades da
  série e na grandeza mostrada (ex.: NDVI). *Date* 0 = a data do mapa: o
  manifesto declara `map_date`, a ponte recebe `map_year` e o gráfico é
  ajustado de novo quando a data muda.
- **Copy Python**: o código não é escrito à mão por ferramenta. Numa rodada
  por pixel, a ponte grava as chamadas do Zeit que a ferramenta faz (as
  funções públicas do módulo, embrulhadas só na thread do pedido, só as
  chamadas de primeiro nível; `vars(zeit)`, não `dir`: o `dir` lista as
  entradas preguiçosas e o `getattr` importaria o `zeit.ai`, que puxa o
  torch) e devolve o código com os valores resolvidos (ex.: o início e a
  frequência do BFAST Monitor). O Janus escreve antes a leitura da mesma série
  com rasterio (banda, diferença normalizada, máscara de qualidade, nodata,
  escala; a ROI com o polígono por `rasterize`), as estatísticas do painel
  (média, OLS e Sen por ano) e, para as multibanda, as bandas por função em
  refletância × 10000 e os códigos Fmask. Toda ferramenta com modo pixel
  devolve as suas chamadas (autoteste do Zeit).
- Autoteste (`--selftest-ui`): 140–145 a composição em C com overview a 1:2
  (presets pelos nomes das bandas; pixels do mapa = bandas do arquivo
  realçadas, no overview e, com zoom, pixel a pixel; outra data; data fixa;
  a série intacta); 150–154 o código copiado rodado pelo Python do runtime:
  pino com Fmask e Mann-Kendall (a mesma série, 4 datas mascaradas), ROI
  poligonal (a mesma média em todas as datas), CCDC na série `landsat` (as
  bandas, os códigos Fmask e a chamada rodam).

### 0.33.0 — Fases 20 a 22: ROI poligonal, camadas vetoriais, interpretação e animação
- Pedidas em 2026-10-14 (ver "Vetores, ROI poligonal e animação" em
  Decisões, com as medidas).
- **ROI poligonal** (fase 20): `R` (ou View → Draw ROI polygon), cliques nos
  vértices e fechar no primeiro, com duplo clique ou `Enter` (`Backspace`
  desfaz, `Esc` cancela); arrastar depois do `R` desenha à mão livre e fecha
  ao soltar. A ROI em todas as camadas (as reprojetadas recebem o polígono
  densificado), no PNG e na animação.
- **Camadas vetoriais** (fase 21): File → Add vector layer, o painel Layers,
  soltar na janela, o painel Files (agora lista vetores) ou a linha de
  comando (`jn serie/ parcelas.gpkg`). Cor, mostrar/esconder, remover, Zoom
  to it; atributos de um ponto ao passar o mouse (linhas e polígonos com
  `Alt`); `Alt` + clique num polígono = ROI (com os buracos). Nos PNG e nas
  animações com "Pins, ROI and vector layers".
- **Extract series**: CSV largo ou longo das séries de todos os elementos,
  da camada ativa ou de todas as visíveis, em segundo plano (Exports).
- **Interpretação** (painel Interpretation, ao lado de Statistics): `N` /
  `Shift+N`, rótulos `1`–`9` (`0` limpa), `D` / `Shift+D`, notas, *Skip
  labelled*, *Next after a label*, zoom mínimo em cada elemento; salvo na
  pasta de dados e retomado; *Export table...*.
- **Animação** (fase 22): File → Export animation (`Ctrl+Shift+A`): datas de/até
  (ao contrário toca para trás; num espectro, bandas), passo, quadros por
  segundo (padrão: a velocidade do mapa), 1x/2x, fundo do mapa ou branco,
  carimbo da data (grande, com a camada e o modo), legenda, **barra de
  escala** (nova, também no PNG: distância geodésica na linha do centro),
  pinos, ROI e vetores; o crédito do mapa de fundo sempre que ele aparece.
  - Cada quadro é desenhado como o PNG (offscreen, marcas na CPU), um por
    quadro da interface, só quando a data, os tiles de detalhe do zoom (até
    20 s, `TileManager::missing()`) e os do mapa de fundo estão na GPU. A
    vista fica congelada atrás de um popup modal com progresso e Cancelar; a
    data volta no fim ou no cancelamento. Os quadros vão para uma fila de 3
    (a memória não cresce com a animação) e são codificados numa thread;
    arquivo `.part` renomeado no fim.
  - **GIF sem biblioteca** (`src/gif.*`): paleta por quadro (exata com ≤ 256
    cores, senão corte mediano de um histograma de 6 bits por canal — com 5
    bits os gradientes dos colormaps viravam faixas), Floyd–Steinberg
    opcional, LZW de 9 a 12 bits, laço infinito, atraso em centésimos.
    Medido (Release, 1 núcleo): quadro de 2009 × 768 (1,5 Mpx) em ~6 ms de
    paleta + ~11 ms de LZW; 5 quadros = 779 KB; erro contra o mapa 0,37 por
    canal em média, 2 no máximo.
  - **MP4 (H.264) e WebM (VP9) pelo ffmpeg externo**: o caminho em Settings
    (Video export), senão ao lado do Janus, senão no PATH; quadros RGBA crus
    pela entrada padrão, largura/altura pares, `-crf 18`/`yuv420p`/
    `+faststart` (MP4), `-crf 32 -b:v 0` (WebM), sem janela de console; a
    saída vai para `ffmpeg.log` e as últimas linhas aparecem no erro. Sem
    ffmpeg, MP4 e WebM ficam desligados com a dica de instalação. 5 quadros
    de 2008 × 768 = 22 KB.
  - `platform::ChildProcess` (CreateProcess + CREATE_NO_WINDOW; posix_spawn) e
    `platform::findOnPath`: nada de sistema operacional no código comum.
- `--measure-vectors IN VEC...` (desenvolvimento): ler, pôr na grade,
  desenhar, apontar e extrair, com tempos.
- Autoteste (`--selftest-ui`, depois dos espectros): 110–115 um L côncavo
  desenhado como polígono (vértices clicados, o último duas vezes como num
  duplo clique) contra a CPU em B, A (deslocada) e F (UTM 22S), e o contorno
  no PNG; 120–125 vetores escritos na hora (GeoJSON em lon/lat com um ponto em
  0 N 0 E, GeoPackage em UTM 22S com um polígono com buraco e uma linha, CSV
  sem CRS): postos a 2e-7 px de onde foram escritos, apontados, o polígono
  com buraco como ROI (80 × 70 − 30 × 30 = 4700 pixels), as tabelas (largas
  em B, A e F; longa no polígono = média da ROI) contra os arquivos, o PNG, a
  interpretação com `N`, `2` e `D` como digitados, salva, retomada e
  exportada (GeoPackage com geometrias, CSV com lon/lat); 130–137 a animação
  (o GIF decodificado quadro a quadro contra o mapa, o MP4 conferido pelo
  ffprobe quando há ffmpeg, um cancelamento).

### 0.32.0 — Fase 19: hiperespectral
- Pedida em 2026-10-10, depois de olhar o EnMAP e a EnMAP-Box: hiperespectral
  em geral, com o EnMAP como primeiro caso, sem replicar a EnMAP-Box (ver
  "Hiperespectral" em Decisões, com as medidas de cada etapa).
- Um arquivo cujas bandas têm comprimento de onda (ENVI, o domínio IMAGERY do
  GDAL ou o `METADATA.XML` de um produto EnMAP) abre como espectro: eixo em
  nm, quebrado onde faltam bandas, cor verdadeira e outras composições, a
  pasta de um produto (ou a do zip extraído) abre só a imagem espectral.
- Índices por comprimento de onda (NDVI, NDRE, NDWI, NDMI, NBR, NDSI, PRI):
  numa cena, como um mapa à parte; numa série de cenas (que abre em NDVI),
  na seção Bands.
- Componentes principais (cena ou ROI) e similaridade espectral (cosseno)
  pelo código dos embeddings; dimensões sem dados lidas como 0.
- Também nesta versão: a contagem de vetores saturados do autoteste de
  embeddings (dois por pixel na mudança entre anos) e o aviso de GeoTIFF
  comprimido pixel-interleaved.
- Autoteste: entrada G do `--selftest-ui` (estágios 90–100), também no CI.

### 0.31.1 — Temas Studio e Graphite, atalhos novos
- Dois temas de interface: **Studio** (cinza médio, texto escuro, gráficos com
  fundo escuro) e **Graphite** (cinza escuro, destaque amarelo).
- Atalhos pedidos em 2026-10-10: `F` ajusta o mapa à janela (era `H`); `S` liga
  e desliga o fundo de satélite (Esri World Imagery, ou a fonte de imagem já
  escolhida; None e OpenStreetMap viram Esri); a cortina passou de `S` para
  `C`; `P` toca/pausa a série (era a barra de espaço); a barra de espaço mostra
  e esconde a camada ativa.

### 0.31.0 — Fase 18: CODED, NDFI, Tmask, SOM e concordância
- Pedida em 2026-10-10, depois de um levantamento do que o Zeit tem e o Janus
  não usava (ver "Mais do Zeit" no backlog). Tudo pela API pública do Zeit
  0.52.1 (`zeit.unmix`, `zeit.coded`, `zeit.tmask`, `zeit.som`,
  `zeit.agreement`), sem dependência nova no runtime: o CODED sem pontos de
  treino separa floresta pelo NDFI (0,5), o que dispensa o scikit-learn.
- **Ponte**, três capacidades novas (o C++ continua genérico):
  - **saídas de série** (`"series": true`): um GeoTIFF com uma banda por data,
    as datas nas descrições das bandas com o rótulo do Janus (mesma
    granularidade), Int16 com escala quando cabe (NDFI: 1e-4); o Janus abre
    como camada nova sem tirar a ativa, como os embeddings;
  - **ajuste antes das faixas** (`fit`): o modelo é ajustado numa amostra de
    64 linhas espalhadas pela janela e chega às faixas em `ctx["model"]`; o que
    ele devolve em `model["outputs"]` vai para o resultado (os nomes das
    classes e as **séries típicas**, que o gráfico desenha para a classe sob o
    cursor, na cor dela). A estimativa inclui o ajuste (`sec_fixed`, medido com
    16 linhas para não segurar o processo do gráfico);
  - **ferramentas sobre resultados** (`"input": "layers"`): um parâmetro do tipo
    `layers` lista mapas já mostrados (filtrados pela unidade, ex. `year`), de
    qualquer série; a ponte põe todos na grade do primeiro (`WarpedVRT`,
    vizinho mais próximo).
  - Saídas que dependem de um parâmetro (`"when"`), ex. as frações do NDFI.
- **Bug** da 0.7.0: as unidades "automáticas" do CCDC eram decididas de novo em
  cada faixa (o `ctx` de cada janela é uma cópia), não uma vez por rodada como
  dizia o comentário; agora um `ctx["cache"]` compartilhado guarda a decisão.
  As unidades de refletância passaram para o `zeit_common` (CCDC, NDFI, CODED,
  Tmask).
- **CODED**: estratos (floresta, não floresta, degradação, desmatamento,
  distúrbio) com um colormap próprio (`Strata`), datas da primeira e da última
  mudança, variação do NDFI, NDFI médio do treino. No gráfico: linhas nas
  mudanças e, quando a camada mostra uma diferença normalizada, o NDFI de cada
  observação e a média do treino.
- **Tmask**: o modelo cobre a série inteira, então depois de uma mudança brusca
  e duradoura (desmatamento) as observações podem ser marcadas como nuvem —
  medido na série sintética: 22 de 72 no pixel desmatado. Dito na ajuda.
- **SOM**: neurônios que nenhum pixel da amostra escolheu ficam de fora (os
  clusters são numerados sem buracos); lacunas interpoladas no tempo (ou o
  pixel fica sem cluster); no máximo 12 clusters (as cores qualitativas).
- **Concordância**: a data conta pelo ano civil (como o ano de detecção do
  LandTrendr); consenso, quantos mapas concordam (e a fração), quantos têm
  mudança, espalhamento dos anos.
- **Autotestes**: `make_selftest_data.py` ganhou `landsat` (mensal 2016–2021,
  azul..SWIR2 + Fmask, degradação em 2019, corte raso em 2020 e névoa que o
  Fmask não pega), rodado também no CI com `--selftest-zeit`, que agora confere
  as saídas de série (abrem com as mesmas datas) e roda a concordância nos
  mapas de datas que as outras ferramentas fizeram. Nele o CODED acha a
  degradação em 2019-06 (NDFI depois 0,87: floresta) e o desmatamento em
  2020-04. O `--selftest-ui` simula uma rodada terminada: a série vira camada
  sem trocar a ativa, o mapa de classes carrega com as séries típicas.

### 0.30.0 — Exportação conferida, atalhos, reset do layout
- Pedida em 2026-10-10: um atalho para voltar a interface ao estado padrão, e
  garantir que as saídas (LandTrendr, embeddings) podem ser salvas como raster
  novo, com atalhos para salvar e exportar.
- **Bug**: `uiExport()` (o popup de opções de File → Export map as PNG / values
  / rendered view) existia desde a 0.19.0 mas nunca era chamado: os itens do
  menu não abriam nada. Os autotestes chamavam `exportPng` & cia. direto; agora
  o `--selftest-ui` digita os atalhos (eventos de tecla no ImGui) e confere que
  cada popup abre — falha sem a correção.
- **Embeddings como GeoTIFF** (File → Export embeddings, `Ctrl+Shift+M`): a
  visualização mostrada, área visível ou camada inteira, Float32 na grade e no
  CRS da camada; recalculada **em resolução total dos arquivos** (não do store
  Int8): PCA = os 6 escores (sem esticamento, nome com a variância), similaridade
  de cosseno à referência, distância de cosseno entre os anos; modelo, ano,
  licença e atribuição nos metadados. Conferido contra a imagem da tela no
  AlphaEarth 2017–2024 (PCs a ≤ 0,0012, similaridade e mudança a ≤ 0,0005).
- **Store**: a faixa Int8 de cada dimensão saía de blocos do ano do meio; em
  2024, 60% dos vetores do AlphaEarth tinham uma dimensão cortada (1,6% dos
  valores). Agora vem de uma amostra de todos os anos (cada ano em outros
  lugares da imagem, 65 536 vetores no total): 4% dos vetores com alguma
  dimensão no limite; leitura inicial 0,11 → 0,26 s nesses 8 anos.
- **Saídas do Zeit**: Save all outputs of this run (clique direito num
  resultado, File → Export Zeit result, `Ctrl+Shift+S`): todas as saídas da
  rodada (as 7 do LandTrendr) numa pasta, avisando o que seria substituído;
  nomes `<camada>_<ferramenta>_<saída>.tif`. `Ctrl+S` salva o resultado de
  cima.
- **Atalhos**: `Ctrl+E` PNG, `Ctrl+Shift+E` valores, `Ctrl+Shift+V` vista,
  `Ctrl+Shift+M` embeddings, `Ctrl+J` janela Exports (Command no Mac); nada com
  `Ctrl+Alt` (AltGr nos teclados ABNT/europeus). Não disparam com um popup de
  opções aberto.
- **Reset do layout** (View → Reset layout, `Ctrl+Shift+R`): os painéis voltam
  ao layout inicial, as janelas flutuantes (Exports, Tasks, Log, Settings) ao
  tamanho e lugar da primeira vez (`ImGui::ClearWindowSettings`, também de
  outro monitor), os mapas extras à direita do principal; os painéis abertos
  continuam abertos. Testado no `--selftest-ui` (painel desencaixado e janela
  movida, depois o reset).
- `--selftest-embeddings-ui` não grava mais o layout do usuário.

### 0.29.0 — Fase 17: embeddings (AlphaEarth, TESSERA)
- Pedida em 2026-10-10: ver embeddings de modelos de fundação muito rápido,
  baixados pelo Zeit, com PCA como RGB em C++ otimizado, PCA local da ROI,
  similaridade a um pino, perfil latente, suporte aos formatos (GeoTIFF de
  64/128 bandas) e, sobre qualquer série (ex.: a do LandTrendr), "adicionar
  embeddings da área visível" como o basemap, com barra de progresso.
- **Camada de embeddings**: reconhecida pela etiqueta `ZEIT_EMBEDDING` do Zeit
  ou pelas bandas `A00`...; pasta com um GeoTIFF por ano, GeoTIFF único de um
  ano, ou o arquivo único do `zeit.save_raster` com todos os anos (bandas
  `<data>_A00`; cada data passa a ter uma base de bandas no arquivo,
  `Layer::bandBase`). As ferramentas temporais do Zeit ficam desabilitadas
  nelas.
- **Store** (`embedding.*`): todos os anos na resolução que cabe na memória do
  overview, Int8 com escala por dimensão (faixa dos percentis 0,1–99,9 de uma
  grade de blocos do ano do meio, +5%), validade e norma de cada vetor. Lido
  **bloco a bloco** em resolução total, no tipo do arquivo, todas as bandas
  numa chamada: com reamostragem ou conversão de tipo o GDAL lê banda a banda
  arquivos pixel-interleaved e descomprime cada bloco uma vez por banda — os 8
  anos de TESSERA (128 bandas) levavam 31 s; agora 4 s (AlphaEarth, 64: 1 s).
- **PCA**: média por somas inteiras dos códigos Int8; covariância em blocos de
  256 vetores transpostos com micro-kernel 2 × 4 (AVX2+FMA; SSE2; NEON;
  escalar como referência), acumulada em double; os 6 primeiros autovetores
  por iteração de subespaço (bloco de k + 6, Rayleigh-Ritz, Jacobi no bloco),
  sinal fixado pela maior carga; esticamento pelos percentis da amostra.
  Medido (18 threads, AVX2): 65 536 vetores de 128 dimensões em ~10 ms
  (covariância 4 ms; 19 ms sem SIMD; autovetores 0,4–2 ms em 5–17 iterações);
  imagem de 1 Mpx em ~4 ms (perto da banda de memória: 128 MB lidos).
  Conferido contra um PCA ingênuo em double na mesma amostra (autovalores e
  variância total iguais) e contra o numpy nos dados em float (TESSERA 24,7 /
  13,5 / 9,2 % contra 23,6 / 13,9 / 9,4 % no Int8: a amostra).
  - Corrida achada no teste: a chave da base dizia só "completo ou não", e uma
    base de parte dos anos podia ficar valendo; agora a chave inclui os anos
    lidos (refaz a cada ano que chega, ~6 ms).
- **Imagens** no motor de fundo (a requisição mais nova de cada tipo vence):
  PCA → RGBA (escala, média e esticamento dobrados nos pesos: 3 produtos
  internos Int8 × float por pixel), similaridade de cosseno (cursor ao vivo,
  pino ou média da ROI; ano mostrado ou fixo), mudança (1 − cosseno com o ano
  anterior ou um ano fixo). Desenhadas como imagem (`drawImage`, agora com
  amostragem nearest também no Metal) ou mapa float com colormap, pelo warp
  quando a camada está em outro CRS. Durante a animação o ano seguinte é
  calculado antes.
- **Painel Embeddings**: visualização, escopo do PCA, componentes, esticamento,
  variância explicada, referência, faixas; similaridade ao longo dos anos do
  cursor e dos pinos; perfil latente.
- **Download** (Layers → Embeddings, ou no painel): fonte, anos, célula (10 m
  ou média em 20–100 m), área visível ou ROI, tamanho estimado e limite (8
  GB). Job do Zeit (`task_embeddings.py`): Int16 com escala por banda,
  pixel-interleaved, blocos de 256, DEFLATE; progresso por faixa de linhas. A
  camada entra por cima sem tirar a série ativa. Teste de ponta a ponta: série
  de 30 m em SIRGAS 2000 / UTM 23S, AlphaEarth 2023–2024 de 1,2 × 1 km baixado
  em ~13 s e reprojetado de EPSG:32723.
  - TESSERA chega a |v| = 17,6 (1e-7 dos valores acima de 16): faixa do Int16
    ±32.
- Runtime: zarr, obstore, numcodecs, pyarrow, requests, shapely; `geotessera` e
  `geopandas` sem dependências (`embeddings-requirements.txt`).
- Autotestes: `--selftest-embeddings` (kernels contra os escalares, espectro
  conhecido, tempos) e `--selftest-embeddings-ui PASTA [SAÍDA]` (store, PCA
  global e da ROI, similaridade a um pino = 1 nele, mudança em [0, 2], PNGs de
  cada visualização; com uma série que não é de embeddings, baixa os da área
  visível e os testa sobre ela).

### 0.28.0 — Zeit 0.52.1, só pela API pública
- O Zeit 0.25 → 0.52.1 quebrava a ponte: `import zeit` passou a exigir rioxarray e
  pyproj; `zeit.ccdc`, `zeit.landtrendr` e `zeit.smooth` viraram funções (os
  módulos agora são privados); e o motor do BFAST Lite mudou as linhas da saída,
  então a ponte lia quebras falsas sem erro nenhum.
- Toda ferramenta chama agora a API pública: `zeit.landtrendr` +
  `zeit.extract_events`, `zeit.ccdc`, `zeit.bfast`/`bfast_lite`/`bfast_monitor`,
  `zeit.mann_kendall`, `zeit.phenology` (por estação), `zeit.twdtw` e
  `zeit.smooth`; nenhum `zeit._core`. `zeit_common.py` passa a série ou o bloco
  como cubo xarray com as datas reais (um pixel é um bloco 1 × 1) e devolve os
  resultados como arrays.
- O que muda nos resultados (convenções do Zeit): LandTrendr não conta segmento
  plano como evento; quebras do BFAST na primeira observação depois delas, com a
  magnitude do modelo; Smoothing (Whittaker) usa o espaçamento real das datas
  (parâmetro `lmbda`); TWDTW com a distância do pacote R twdtw (`steepness`,
  `midpoint`, `cycle`, `max_elapsed`; o padrão mede o tempo entre as datas e não
  casa datas a mais de 365 dias, para os padrões de série inteira dos pins).
  CCDC e Mann-Kendall dão os mesmos números.
- Contornos: `zeit.phenology` não acha estação numa série com NaN (as lacunas
  continuam interpoladas com peso 0); o kernel numba de `extract_events` compila
  a cada processo (~3 s), então a ponte aquece as ferramentas em segundo plano
  depois do `hello` (gancho `warmup`).
- Runtime: rioxarray 0.23.0 e pyproj 3.8.0.

### 0.27.1 — Basemap só quando pedido
- O basemap não liga mais sozinho: o liga/desliga deixou de ser guardado no
  `.ini` (a fonte, a opacidade e a URL própria continuam), então cada sessão
  começa sem ele, e abrir outra série também o esconde (adicionar uma camada
  não). Aparece só ao marcar a caixa ou escolher uma fonte. Uma linha `On=` de
  versões anteriores é ignorada.
- Autoteste: a configuração volta desligada; abrir C com o basemap marcado o
  desliga.

### 0.27.0 — Fase 14: painel Analysis, box plot da ROI, favoritos
- Feita sem pedido de recurso específico: o backlog autorizado em 2026-10-08
  ("se tiver mais ideias no IDEIAS.md pode tentar implementar"). Escolhidos os
  itens que dependem só do Janus (nada no Zeit): a fase 14 inteira, o box plot
  da ROI, um ano sobre o outro e os dois itens da árvore de arquivos.
- **Painel Analysis** (View → Analysis; abre como aba ao lado do gráfico):
  - *Seasonal*: a série (cursor, pino ou média da ROI) por dia do ano, uma
    linha por ano (cor = ano, escala ao lado; o ano da data atual por cima) e
    a média de todos os anos por mês ± 1 desvio; ou o **mapa de calor ano ×
    dia do ano** (colunas = observações por ano, da mediana do espaçamento,
    entre 2 e 46), nas cores da camada, com a célula da data atual marcada.
    Séries anuais mostram o motivo de não haver o que comparar.
  - *Classes* (categóricos): a **participação de cada classe em cada data**
    (áreas empilhadas ou linhas) e a **matriz de transição** entre duas datas
    (as maiores mudanças, % de pixels que mudaram, tabela com cor proporcional),
    Copy CSV das duas. Contadas no overview, algumas datas por quadro (8 ms),
    para nunca travar a interface.
  - *Scatter*: duas camadas (as alinhadas por transformação afim; outro CRS
    fica de fora) ou duas datas, pixel a pixel na ROI ou na imagem toda (até
    ~250 mil pixels, amostra regular), como densidade (`PlotHistogram2D`),
    com a reta 1:1, mínimos quadrados, r, R², média e RMS de Y − X.
- **Box plot da ROI por data** (lista *ROI* acima do gráfico: média, faixa
  p10–p90 ou box plot): caixa p25–p75, mediana, bigodes até p10 e p90 (os
  mesmos percentis da faixa); some junto com a legenda da ROI. O Copy CSV
  ganhou p25, mediana e p75 (no fim das colunas, para não quebrar planilhas).
- **Painel Files**: **favoritos** (clique direito numa pasta; no topo da
  árvore; guardados no `.ini`) e, no tooltip de cada pasta listada, **o que
  ela abriria**: "41 rasters, 1985 to 2025, yearly", com as datas lidas dos
  nomes pela mesma regra do `openCube` (`describeSeriesFiles`).
- **Soltar com Shift adiciona como camada** (sem Shift, substitui como antes).
  Durante o arraste a janela pode não ter o teclado: o estado do Shift vem do
  sistema (`platform::shiftHeld`: `GetAsyncKeyState` no Windows,
  `NSEvent.modifierFlags` no macOS; no Linux, o do GLFW).
- Autoteste de UI: calendário (dia do ano em anos bissextos e antes de 1970,
  observações por ano, grade sazonal 3 × 12), prévia de pastas, dispersão de
  A × B (B = A − 0,5: r = 1, inclinação 1, intercepto −0,5, exatos), classes
  de D/E (floresta 11300, pasto 3900, urbano 4800, água 4000 pixels na 1ª
  data; transição só floresta → pasto, 100 pixels) e o painel desenhado nas
  três abas. Não verificado a olho: a janela de teste é invisível.

### 0.26.0 — jobs do Zeit mais rápidos
- Medido onde vai o tempo de um job raster (série de 3000×3000 × 41 datas,
  Float32 LZW em faixas de 1 linha, SSD, 18 threads): Mann-Kendall 22,0 s =
  leitura 21% + cálculo 43% + **escrita 35%**; LandTrendr 24,1 s = 20% + 70% +
  10%. A ponte fazia tudo em fila, e os 7 GeoTIFFs de saída eram comprimidos
  (DEFLATE) numa thread só.
- Agora: compressão nas threads do job (`NUM_THREADS` do GTiff; `ALL_CPUS`
  sem limite) e a próxima faixa lida numa thread enquanto a ferramenta calcula
  a atual (o GDAL lê sem o GIL; disco e CPU trabalham juntos). A leitura vai
  direto para float64 (`out_dtype`), sem a cópia float32 no caminho.
  Escrever em segundo plano também foi testado e não ganhou nada (ficou de
  fora).
- Medido alternando a versão antiga e a nova (a máquina variou ~2× ao longo do
  dia, então só a comparação lado a lado vale): **Mann-Kendall 1,75–1,95×**
  (22,0 → 11,3 s; noutra rodada 43 → 24,5 s), **LandTrendr 1,2–1,25×**
  (24,1 → 20,1 s; 49 → 39 s). Saídas idênticas bit a bit (14 mapas; CCDC em
  12 faixas com bandas e Fmask: 7 mapas, 0 diferenças). Num HD a leitura pesa
  mais e passa a ficar escondida atrás do cálculo (não medido).
- Memória: duas faixas ao mesmo tempo no máximo (a que calcula e a próxima).
  Pico medido 3,07 → 3,50 GB na série de teste; numa cena de 7441 px de
  largura, uma faixa de 512 linhas × 41 datas em float64 tem ~1,25 GB (a cópia
  float32 que saiu economiza ~0,6 GB).
- O contexto de cada faixa (bandas e Fmask das ferramentas multibanda) agora
  vem com ela (`Inputs.read` devolve `(stack, ctx)`): com a leitura adiantada,
  o `ctx` compartilhado seria sobrescrito antes de a ferramenta usá-lo.
- Ainda dá para ganhar mais nos jobs com os dados num HD: o job relê os
  arquivos originais mesmo quando o cache em resolução total (no SSD) já tem
  tudo. O Python não lê esse formato; o Janus teria que entregar os dados ao
  processo do Zeit. Fica para depois. (Deixou de valer: o `zeit-core` passou a ser
  ligado no executável.)

### 0.25.0 — exportação com destino, tamanho da fonte, árvore que segue, logs do Zeit
- **Exportar: onde salvar à vista** (pedido em 2026-10-08: o diálogo do sistema
  só aparecia depois de "Save...", e não se via o destino). A janela de
  exportação tem *Save to*: o caminho completo, editável (um nome sozinho vai
  para a pasta da última exportação), **Browse...** abre o diálogo do sistema;
  avisa se a pasta não existe ou se o arquivo será substituído. A pasta da
  última exportação fica no `.ini` (antes só valia na sessão); sem ela, a da
  camada ativa.
- **Tamanho da fonte** em Settings (10–28 px, padrão 13). Em 13 px fica a
  fonte em pixels do ImGui (o visual de antes); nos outros tamanhos, a fonte
  escalável que vem no ImGui 1.92 (`AddFontDefaultVector`), nítida em qualquer
  tamanho. Aplicada entre quadros, antes do `NewFrame`. Só a fonte muda: as
  larguras fixas dos widgets continuam (o motivo de a escala ter ficado de fora
  na fase 16). As figuras exportadas continuam com o texto a 13 px, como as
  cores, que não mudam com o tema.
- **Árvore de arquivos vai ao que é aberto** (opção em Settings, ligada por
  padrão): de qualquer origem (painel, File → Open, arrastar, linha de
  comando), expande até a pasta, rola até ela ou até o arquivo, e lista a
  pasta de novo (arquivos novos aparecem). Só sob a raiz mais próxima (a pasta
  do usuário, não também o `C:\`). Corrigido junto: o "Reveal in tree" do
  Recent mantinha as pastas do caminho presas abertas.
- **Log de cada execução do Zeit** (pedido em 2026-10-08): antes, o stderr de
  todos os processos ia misturado para o `zeit.log`, e o progresso, as saídas e
  os erros do protocolo não ficavam em lugar nenhum. Agora cada job raster tem
  o seu `job.log` na pasta dos resultados (ao lado do `job.json`): cabeçalho
  (ferramenta, parâmetros, janela, threads), o stderr do processo (o filho
  escreve direto no arquivo, sem pipe novo), o progresso (a cada 10% ou 5 s:
  o bridge manda até 4 por segundo, o que daria ~14 mil linhas por hora), cada
  saída e o fim (concluído, cancelado ou falhou, com o código de saída). O
  `zeit.log` continua com o processo do gráfico e ganha uma linha por job com o
  caminho do log. Execuções por pixel não são registradas uma a uma (são
  milhares, a cada movimento do cursor); os erros delas continuam no
  `zeit.log`.
- **Janela Log** (Tools → Log, opcional; ou o botão **Log** de cada tarefa):
  escolhe o log de um job ou o `zeit.log`, lê só o que o arquivo ganhou (4
  vezes por segundo, os últimos 2 MB de um arquivo grande), desenha só as
  linhas visíveis (`ImGuiListClipper`), segue o fim a menos que se role para
  cima, e colore tracebacks/erros, avisos e os cabeçalhos.
- Autoteste de UI (etapas 70–74): a fonte nova vale no quadro seguinte e volta;
  a árvore chega ao primeiro arquivo de A; o caminho digitado na exportação
  (nome sozinho, extensão, `.tiff`, aspas coladas do Explorer); a janela Log
  mostra as linhas de um arquivo e o que ele ganha. `--selftest-zeit` confere o
  log de cada job (ferramenta, progresso, todas as saídas, o fim).

### 0.24.0 — Fase 16: configurações, threads de processamento e temas
- Janela **Settings** (File → Settings, `Ctrl+,`): tema; threads de
  processamento; memória do overview e caches (saíram do painel Performance,
  que ficou só com as medições). Tudo guardado no `.ini`; `--budget` e
  `--threads` valem só para a execução.
- **Threads de processamento** (padrão: núcleos lógicos − 2, pedido em
  2026-10-08: o processamento não deve ocupar todos os núcleos): leitores do
  Janus em SSD (até 12; no HD continua 1, decisão de disco), pool interativo
  (até 4), decodificadores do cache em resolução total, exportações (inclusive
  o `NUM_THREADS` do GDAL). Os pools mudam de tamanho na hora
  (`JobPool::setThreads`). `GDAL_NUM_THREADS` global ficou de fora de
  propósito: ligaria a decodificação multi-thread em todo leitor (medido mais
  lento no HD: 79 s contra 48,7 s).
- **Zeit**: `OMP/NUMBA/MKL/OPENBLAS_NUM_THREADS` + `JANUS_THREADS` no ambiente
  dos processos (Win32 e POSIX) e `n_jobs` nas ferramentas: o Zeit ignorava o
  ambiente com `n_jobs=-1`, e o LandTrendr sobrescrevia `OMP_NUM_THREADS`.
  Medido (20 núcleos, BFAST 256×256×96): pico de 19,1 núcleos antes → 18,15 no
  padrão e 4,07 com limite 4; 21,6 s (sem limite) / 25,9 s (18) / 66,7 s (4).
  O processo que ajusta o gráfico é trocado em segundo plano quando ocioso
  (~2,2 s); jobs em andamento mantêm o seu limite.
- **Temas**: Escuro (o de antes), Claro, Clássico e Janus (cores da identidade
  visual). Cores fixas de texto e de séries do gráfico passaram a vir do tema
  ou a ser ajustadas por contraste (texto ≥ 4,5:1, séries ≥ 3:1, conferido no
  autoteste para os quatro temas). O mapa e as exportações não mudam com o
  tema.
- Escala da interface (fonte para 4K) ficou de fora: muitas larguras de
  widgets são fixas em pixels e a exportação PNG usa a fonte da interface.
  (Feita em 2026-11-01: as larguras crescem com a fonte; ver "Produto".)
- Feita em paralelo com a fase 15; no merge, as etapas do autoteste de threads
  do Zeit passaram de 50–52 (também usadas pelo mapa de fundo) para 60–62.

### 0.23.0 — Fase 15: mapa de fundo
- Fontes: **Esri World Imagery** (até z18), **Sentinel-2 cloudless 2016**
  (EOX; o único ano em CC BY 4.0, os de 2017 em diante são CC BY-NC-SA),
  **OpenStreetMap** (2 conexões, User-Agent do Janus, cache de 7 dias, como
  pede a política de uso) ou **URL XYZ própria** (`{z}/{x}/{y}`, `{-y}`, `{s}`,
  zoom máximo, tiles de 256/512, atribuição digitada). Sem Google pronto.
- Pelo driver WMS/TMS do GDAL (curl + cache em disco de 512 MB em
  `cache/basemap`; sem dependência nova). Só os tiles da vista, no zoom da tela
  mais uma prévia 3 níveis acima, num pool próprio, os mais novos e os do
  centro primeiro, descartando os que saíram da tela; LRU de 128 MB na GPU;
  tile que falta mostra o nível mais grosso já carregado; nada bloqueia.
- Desenhado primeiro em tudo (mapa, painéis, cortina com a opção "Basemap
  only", PNG e vista exportados), pela grade de warp da 0.22.0 até um quadro
  em EPSG:3857 em volta da camada ativa. A opacidade esmaece os tiles em
  direção ao fundo (níveis sobrepostos não se misturam duas vezes). Atribuição
  sempre no canto inferior direito, também no PNG e na tag de copyright do
  GeoTIFF.
- Desligado por padrão: com "None" nada toca a rede nem o driver WMS; com uma
  fonte salva, nada antes do 3º quadro. Sem série aberta (ou sem CRS) não há
  mapa de fundo: o espaço do mapa é a grade da camada ativa.
- Medido (vista de 1600×900, 80 tiles): Esri 1,5 s, EOX 2,4 s, OSM 3,8 s da
  internet; ~55 ms do cache do GDAL; primeiro tile em 80–270 ms. Pedir a vista
  custa 7 µs por quadro; render de 400×300 0,20 → 0,25 ms; primeiro quadro
  igual (~150 ms).
- Certificados: no Windows o curl do conda usa Schannel (repositório do
  sistema). No Linux/macOS o curl do conda procura o `cacert.pem` no prefixo
  de build, que não existe no pacote: o Janus aponta para o bundle do sistema
  ou para o `share/ssl/cacert.pem` empacotado (`platform::caBundlePath`).
- Autoteste sem rede: pirâmide `file://` local; pixels conferidos contra o
  PROJ (3508 pixels, diferença 0), prévia no tile que falta, por baixo das
  camadas, opacidade, painéis, cortina, exportação; nenhum dataset WMS aberto
  com "None".
- CI: o teste da maior queda (fase 12) falhou uma vez no Linux (Xvfb + Mesa)
  com "drop magnitude differs from the CPU" e passou ao rodar de novo; não
  reproduziu no WSL (GPU e llvmpipe, 6 rodadas) nem no Windows. Causa não
  achada: o teste agora imprime o pixel, os dois valores e a série se falhar.

### 0.22.0 — Fase 9: reprojeção e ROI em todas as camadas
- Camadas com outro CRS ou com grade rotacionada passam a ser desenhadas no
  mapa: **grade de warp na GPU** (64 células no lado maior, dobrada até o erro
  bilinear nos centros das células ficar < 0,05 px, no máximo 512), em RG32F
  lida com `texelFetch` e interpolada no shader (GL e Metal) em precisão
  total: a filtragem da GPU tem só ~8 bits nos pesos (~0,4 px de erro numa
  cena). Mesmo CRS sem rotação continua no caminho afim.
- Cursor, pinos, séries das outras camadas, ROI, pedidos de tiles, vista ao
  trocar a camada ativa e transecto usam a transformação **exata** do PROJ
  (OGR), criada uma vez por par de camadas (`src/reproject.*`).
- Tiles de detalhe e resultados do Zeit de camadas reprojetadas também passam
  pelo warp (painéis de mapa e cortina; no mapa principal as camadas não
  ativas ficam no overview, como já era).
- Medido numa cena Landsat (7441×7317, UTM 23S): erro de 0,002 px contra UTM
  22S, 0,013 px contra EPSG:4326, 0,0005 px numa grade rotacionada 10°; grade
  feita em ~1–2 ms; custo por quadro desprezível (0,03 → 0,08 ms num render de
  400×300 com leitura de volta).
- **ROI em cada camada visível** ("All visible layers"): os pixels com centro
  dentro do retângulo (nas reprojetadas, polígono de 64 pontos aplicado como
  máscara por scanline, lido pelo cache em resolução total quando existe),
  com média e p10–p90 no gráfico e uma coluna por camada na tabela.
- Autoteste com F = B em UTM 22S (gdalwarp, vizinho mais próximo, giro de
  ~2,3°): séries idênticas às de B, ROI igual a 4e-5, 7500/7500 pixels do mapa
  em resolução total iguais aos de B; o CI gera e passa F.
- Limites: transformações só na thread principal; antimeridiano e polos podem
  perder células da grade; Copy CSV não inclui as ROIs das outras camadas;
  ROIs de camadas categóricas não vão para o gráfico.

### 0.21.1 — ícone novo
- O ícone do programa (Windows, macOS, Linux e instalador) passa a ser o da
  identidade visual (`branding/icones`: a cabeça dupla em pixels); saiu o
  `tools/make_icon.py`, que desenhava o antigo (camadas + série).

### 0.21.0 — Fase 13: cache em resolução total
- Blocos de 64×64 **por data**, não blocos com todas as datas (como o backlog
  previa): um bloco com o tempo inteiro só existe depois de ler todas as datas
  (cubo de ~9 GB na RAM ou uma segunda passada). Por data, o cache sai da
  mesma leitura do overview, cada data vale assim que é gravada e a retomada é
  data a data, como no cache do overview. Série = 41 leituras de ~11 KB:
  **0,7–1,0 ms**.
- Compressão sem perda: bits do float como inteiro, diferença com o pixel
  anterior, zigzag, planos de bytes, zstd nível 1 pelo registro de compressores
  do GDAL (`CPLGetCompressor`; sem dependência nova; zlib se o GDAL não tiver
  zstd). Medido em blocos reais: 1,42× (zstd puro 1,17×, shuffle + zstd 1,31×,
  deflate 1,43× mas ~10× mais lento, lz4 1,32×); **6,3–6,7 GB por cena** (8,9 GB
  brutos). Valores bit a bit iguais aos do GDAL, inclusive em janelas
  subamostradas (aritmética do vizinho mais próximo do `rasterio.cpp` do GDAL
  3.11; 300 janelas reais, 0 diferenças).
- No HD, na primeira abertura, a passada do overview lê as datas inteiras e
  monta os dois caches: uma thread lê o arquivo em sequência na frente (4 MB
  por vez) e 4 threads decodificam e comprimem a partir do cache do SO. Medido
  a frio: 48,7 s para 38 datas (overview + cache, ~150 MB/s do disco) contra
  52,1 s para 41 datas só do overview. O multi-thread do próprio GDAL (uma
  tarefa por faixa de 1 linha) dava 79 s; só a thread de leitura, 68–71 s.
  Com o overview já em cache, o cache total é montado numa passada própria em
  segundo plano (~54 s por cena).
- Medido: série exata **250–500 ms a frio do HD → 0,7–1,0 ms do cache**; ROI de
  256×256 × 41 datas **~2 s → ~21 ms**. Série, pinos, ROI e tiles de detalhe
  usam o cache nas datas que ele tem e o arquivo nas outras.
- Configuração (painel Performance, guardada no `.ini`): sob demanda / séries
  em HD (padrão) / todas; orçamento de 64 GB com poda pelo uso mais antigo,
  sem apagar caches em uso, e checagem do espaço livre; botão "Build it now" /
  "Resume" por série.
- Limites: as leituras do cache só foram medidas logo depois de montá-lo
  (arquivo ainda na RAM; após reiniciar, estimado 2–4 ms); durante a passada
  própria no HD, pinos e tiles das datas que faltam ainda disputam o disco;
  em COG, janelas subamostradas do cache usam o vizinho mais próximo em
  resolução total (o GDAL usaria o overview do arquivo).

### 0.20.0 — Fase 10: cortina e transecto espaço-tempo
- **Cortina (swipe)**: View → Swipe ou `S`; divisória arrastável no mapa
  principal (arrastá-la nunca move o mapa, nem cria pino ou ROI). À direita,
  outra camada ou a mesma em outra data/modo, escolhida na barra acima do
  mapa: a mesma barra dos painéis de mapa (`uiViewBar`). A comparação é um
  `MapView` desenhado pelo `renderView` num alvo próprio da GPU (slot 1) e
  recortado por coordenadas de textura; com Δ, pede os tiles das duas datas.
- **Transecto (Hovmöller)**: `Ctrl` + arrastar (Mac: `Command`), ou `T` /
  View → Draw transect, traça a linha. Painel **Transect**: distância desde A
  (metros; haversine em EPSG:4xxx) × datas, nas cores da camada (classes nos
  categóricos); valores ou anomalias (cada lugar menos a sua média). Hover
  mostra distância, data e valor e marca o ponto no mapa; clique muda a data;
  Copy CSV. Preenchido na hora pelo overview e depois em resolução total no
  pool interativo (no HD, só depois do overview). A linha segue a camada ativa
  pelas coordenadas geográficas.
- A imagem do transecto é uma textura float desenhada como tile pelo próprio
  renderizador do mapa: nada novo em GL/Metal.
- Autoteste: os dois lados da cortina; o transecto contra o overview e contra
  os valores exatos (16 datas em ~15 ms, erro máximo 5,7e-7); cores da imagem
  e das classes.
- Para depois: transecto na exportação PNG; transecto de várias camadas; linhas
  proporcionais ao tempo real; a barra de status mostrar o valor do lado da
  comparação.

### 0.19.0 — Fase 11: exportação
- **Mapa em PNG** (File → Export map as PNG): renderizado fora da tela a 1×,
  2× ou 4× a resolução da tela (não ampliado), com rótulo de data/modo, barra
  de cores ou legenda de classes, pinos e ROI desenhados na CPU com a fonte do
  ImGui assada no tamanho final. Fundo escuro, branco ou **transparente**: o
  alfa sai de dois renders (sobre preto e sobre branco), sem mudar os shaders.
- **GeoTIFF**: valores da camada ativa na data (o que `readWindow` devolve:
  banda, índice, máscara), área visível ou imagem inteira, Float32, mesma
  grade e CRS, nodata NaN; a **vista renderizada** em RGBA georreferenciado; e
  os **resultados do Zeit** (clique direito no painel Layers → Save as GeoTIFF).
- Tudo com GDAL (MEM + CreateCopy; sem dependência nova), em threads próprias
  com progresso e cancelamento (janela File → Exports); cada arquivo é gravado
  como `.part` e renomeado no fim. `Gpu::readMap` em GL e Metal; diálogo de
  salvar nos três sistemas (`platform::saveFileDialog`).
- Medido (7441×7317 Float32, SSD): valores da imagem inteira em 0,85 s (73 MB);
  PNG 4× (6400×3600) com 80 ms na thread principal + 1,8 s em segundo plano.
- O autoteste exporta de verdade e relê com o GDAL: PNG igual pixel a pixel ao
  mapa, valores iguais à fonte, georreferência conferida.
- Para depois: buscar os tiles do nível da escala exportada (hoje exporta o que
  está carregado), estatísticas e todas as datas em GeoTIFF multibanda, tabela
  de cores para séries categóricas, exportar os painéis de mapa.

### 0.18.0 — Fase 12: mapas de diferença e de maior queda
- Modo **Diferença (valor − referência)**: referência = uma data fixa (padrão:
  a primeira) ou a data anterior (t−1), escolhida no painel Display; paleta
  divergente (BrBG) com faixa automática simétrica em torno de 0; cada camada e
  cada painel de mapa guarda a sua referência.
- Modos **Maior queda: data / magnitude**: a maior queda entre observações
  válidas consecutivas (NaN pulado), datada na observação mais baixa. Sai na
  mesma passada das estatísticas: magnitude em `stats1.w`, data em `stats2`
  (R32F, +22 MB por 5,5 Mpx). A tabela de estatísticas mostra os valores exatos
  calculados na CPU. Desligados para séries categóricas.
- A Δ em resolução total lê os tiles das **duas** datas
  (`forEachVisible(t, t2)`): ficar no overview (4–8× mais grosso) esconderia
  justamente as mudanças pequenas.
- Medido (RTX 3060, 5,5 Mpx × 41): o shader leva ~26 ms; o gargalo era trazer
  as estatísticas para a CPU (zerar o `std::vector` ~30 ms + `glGetTexImage`
  ~45 ms). Com leitura via PBO para um array não inicializado: **~67 ms** no
  total já com as estatísticas novas (antes ~87 ms; ~110 ms sem o PBO).
- Os modos novos são os números 10–12 (os antigos não mudam; uma tabela define
  a ordem no menu). O autoteste de UI compara GPU × CPU em todos os pixels
  (~24 mil quedas, diferença máxima 0) e as cores do mapa.
- Feita por um sub-agente num worktree, em paralelo com as fases 10, 11 e 13.

### Depois da 0.17.0 (sem versão própria)
- `Ctrl+T` abre um painel de mapa; `Ctrl+W` fecha o painel em foco (senão o
  último aberto); o mapa principal nunca fecha.
- Cache do overview gravado data a data, com retomada (ver "Leitura em HD
  mecânico").

### 0.11.0 — Fase 8: dados categóricos
- **Detecção** ao abrir: tabela de cores, nomes de categoria ou tabela de
  atributos (RAT) na banda → categórico; senão, se a primeira data lida tiver
  só valores inteiros e no máximo 40 distintos. Séries contínuas (NDVI etc.)
  ficam como estão. O painel Display liga/desliga à mão (até 256 classes).
- **Cores e nomes**: os do arquivo quando existem; senão uma paleta qualitativa
  (Tableau 20), sem repetir cor quando uma classe só aparece em datas
  posteriores. Legenda editável (cor, nome, mostrar/ocultar a classe) com a
  participação de cada classe. No shader, uma tabela (LUT) valor → cor de 4096
  posições; a amostragem já era "nearest", então as bordas não misturam códigos.
- **Gráfico** em degraus com os nomes das classes no eixo Y; sem tendência nem
  média da ROI (média de códigos não faz sentido). **Estatísticas** de classe:
  classe na data, classe majoritária (% das datas), classes vistas, número de
  mudanças, última mudança ("2006: Forest → Pasture"). Status bar com o nome.
- Só o modo "valor na data" para séries categóricas.
- **Mann-Kendall saiu da tabela de estatísticas** (Z, p-valor e "tendência"):
  o teste completo, com correções de autocorrelação, é a ferramenta do Zeit. A
  inclinação de Sen continua (barata e útil no gráfico).
- `--selftest-ui A B C D E`: D = série categórica com tabela de cores (uma
  imagem por ano, como o MapBiomas), E = mesma série sem tabela; confere
  detecção, nomes/cores, cor do pixel no mapa, cores distintas e o resumo.
- Reprojeção e ROI em todas as camadas passaram para a 0.12.0.

### 0.10.0 — Fase 7: Linux
- Compila no Linux com um ambiente conda-forge (`tsv-linux`: compilador, GDAL,
  cabeçalhos X11/OpenGL), sem instalar nada no sistema. Só um ajuste no código
  comum: `GetMetadata` do GDAL 3.13 devolve `CSLConstList`.
- **`ZeitProcess` POSIX** (`posix_spawn`, pipes com close-on-exec, ambiente
  filtrado como no Windows, stderr no log, SIGKILL para cancelar).
- **`platform` no Linux/macOS**: diálogos via `zenity`/`kdialog` (macOS:
  AppleScript), abrir pastas (`xdg-open`/`open`), detecção de HD por
  `/sys/dev/block`, pasta de dados XDG.
- **Runtime do Zeit no Linux**: `python-build-standalone` 3.12.10 (*stripped*,
  sha256 do `SHA256SUMS` oficial) + wheels manylinux; `strip --strip-debug` nas
  bibliotecas nativas tirou 153 MB (llvmlite e o módulo do Zeit vêm com
  símbolos de depuração). 949 → 638 MB.
- **Pacote portátil** `tsv-<versão>-linux-x86_64.tar.xz` (172 MB): 64
  bibliotecas em `lib/`, RPATH `$ORIGIN/lib`, dados do PROJ/GDAL, runtime,
  `tsv.desktop`. Testado num ambiente limpo (`env -i`, sem conda): `ldd` só
  aponta glibc/OpenGL/X11 do sistema; `--selftest-ui` e `--selftest-zeit` (9
  ferramentas) passam. No Linux o Zeit sobe em ~0,75 s e as tarefas rodam ~2×
  mais rápido que no Windows na mesma máquina.

### 0.9.0 — Fase 6: classificação e suavização
- **TWDTW** (Zeit, feito por um sub-agente): classificação de cada pixel pelo
  padrão mais parecido. Os **padrões vêm dos pinos** (ou da média da ROI) e
  recebem nome de classe na janela da ferramenta (novo tipo de parâmetro
  `patterns`). Mapas: classe (legenda com as cores no painel Layers, nome da
  classe na barra de status), distância e margem para a 2ª classe. Datas em
  dias absolutos (o padrão casa com o mesmo período, não com o dia do ano);
  lacunas da série interpoladas. Em série sintética: 100% dos pixels certos.
- **Suavização** (Zeit: Whittaker e Savitzky-Golay), só no gráfico (ferramenta
  sem saídas raster). Ambas usam o índice das observações, não as datas.
- Mapas de classes: saída com `classes_param` → o resultado traz os nomes; cada
  classe ganha uma cor de paleta qualitativa (Dark, ou Paired com mais de 8).
- `localtime_s` (só Windows) saiu do código comum: `platform::localTime`.
- STL **não** entrou: o Zeit só tem STL dentro do BFAST (C++), sem API Python.
  Expor isso seria mudança no Zeit.
- Ideias do sub-agente para depois: TWDTW "por estação" (padrão de um ano casado
  em todos os anos, como no pacote R) e corte por classe (`abort_threshold` por
  pixel, hoje um escalar no Zeit).

### 0.8.0 — Fase 5: ferramentas mais fáceis de usar
- **Estimativa de tempo** na janela de cada ferramenta, para o escopo escolhido
  (imagem inteira, área visível, ROI). A ponte (`estimate`) roda a ferramenta em
  amostras do centro da série (8, 16 e, quando barato, 64 e 128 px de lado,
  depois de uma chamada de aquecimento) e ajusta *custo fixo por bloco + custo
  por pixel*: o LandTrendr gasta ~1 s por chamada qualquer que seja o tamanho
  (até 200×200 px), então medir só por pixel errava 100×. Medido contra a
  execução real (só o cálculo; leitura e início do processo à parte): BFAST
  6,0 s vs 6,0 s, BFAST Lite 37,7 s vs 37,8 s, fenologia 49 s vs 38 s,
  LandTrendr 1,1 s vs ~1,5 s.
- **Zeit nas outras camadas**: com "All visible layers", a ferramenta do gráfico
  também é ajustada no cursor e nos pinos das outras camadas visíveis (com as
  datas de cada uma); números na tabela de estatísticas.
- Leitura das entradas da ponte reorganizada (`Inputs`), usada pelas tarefas e
  pela estimativa; `--selftest-zeit` compara estimativa e execução.

### 0.7.0 — Fase 4: várias bandas por data, fenologia e CCDC
- **Cubo com várias bandas por data** (um arquivo por data, ex.: reflectância
  Landsat): painel Display → Bands escolhe a banda mostrada ou a **diferença
  normalizada** de duas (NDVI, NDMI, NBR) e a **banda de qualidade** (códigos
  Fmask, bits do `QA_PIXEL` do Landsat Coleção 2 ou máscara 0/1). Uma banda
  chamada Fmask/QA_PIXEL é usada automaticamente. Aplicar reabre a camada **no
  lugar** (posição, nome, pinos, vista e resultados mantidos). O cache do
  overview só muda de chave quando há índice/máscara (caches antigos continuam
  válidos).
- **Fenologia** (Zeit, feita por um sub-agente): início/pico/fim da estação,
  duração, pico, amplitude, R²; mapas para o ano típico (mediana), a estação
  mais recente ou um ano escolhido; no gráfico, linhas no início/fim e marcador
  no pico. Erro de SOS/EOS ~0–1 dia em dados sintéticos (curva Elmore).
- **CCDC** (Zeit, feito por um sub-agente): primeira ferramenta multibanda. O
  protocolo da ponte ganhou bandas por papel (blue…swir2, thermal), códigos
  Fmask (convertidos da regra de qualidade), datas reais e o que a camada mostra
  (`shown`); o Janus lê as bandas do pixel em segundo plano e escreve um VRT por
  banda para as tarefas. O modelo de cada segmento é desenhado no gráfico na
  unidade mostrada (banda ou índice). Em dados sintéticos com nuvens: quebra na
  primeira observação limpa após a mudança em 100% dos pixels alterados, nenhuma
  nos estáveis; ~0,1 ms/pixel em todos os núcleos.
- Painel **Performance** desligado por padrão (View → Performance); abas da
  esquerda: Layers/Files em cima, Display embaixo (layout `layout-0.7.ini`).
- CLI continua só para visualização rápida (decisão registrada acima).
- `--selftest-ui A B C`: abre uma pasta multibanda, confere a máscara automática
  e reabre como NDVI no lugar. `--selftest-zeit` numa pasta multibanda roda as 7
  ferramentas aplicáveis (incl. CCDC com bandas e QA).
- Notas do Zeit para o futuro (relatadas pelos sub-agentes): a fenologia não
  devolve a curva ajustada e tem constantes fixas para 23 obs/ano; o batch do
  CCDC não devolve magnitude/probabilidade (a ferramenta as deriva dos
  coeficientes); suavizadores não tratam NaN.

### 0.6.0 — Fase 3: tendência e quebras
- **Mann-Kendall** (Zeit): original, Hamed-Rao, Yue-Wang (corrigem a
  autocorrelação, comum em composições anuais) e sazonal (Hirsch & Slack, para
  séries intra-anuais). No gráfico: linha de Sen. Mapas: inclinação de Sen só onde
  a tendência é significativa, inclinação, p, Z, tau, classe, intercepto.
- **BFAST**, **BFAST Lite** e **BFAST Monitor** (Zeit), feitos por um sub-agente
  num módulo próprio. No gráfico: **linhas verticais** nas datas de quebra (novo
  tipo de sobreposição `vlines`) e no início do monitoramento. Mapas: número de
  quebras, data e magnitude da maior, primeira quebra / quebra no monitoramento.
  Notas: os índices de quebra do Zeit são posições na série completa (o
  comentário do cabeçalho diz o contrário); a magnitude do BFAST Lite é a
  diferença das médias dos segmentos (o Zeit não a devolve); as versões de um
  pixel do Zeit fixam `min_valid`, então o modo pixel chama o batch com 1 pixel.
- Ponte dividida em núcleo + **módulos por ferramenta** (`tool_*.py`).
- Requisitos novos no manifesto: série **regular** (datas igualmente espaçadas;
  data faltante = banda sem dado) e **mínimo de observações por ano**; o Janus
  desabilita a ferramenta com o motivo.
- `--selftest-zeit` roda **todas** as ferramentas aplicáveis à série (pixel +
  recorte de 256×256) e confere as saídas. Medido (20 núcleos): série anual
  300×200×41 — LandTrendr 3,6 s, Mann-Kendall 1,4 s; série mensal 256×200×144 —
  Mann-Kendall 1,9 s, BFAST Monitor 1,5 s, BFAST 37 s, BFAST Lite 86 s. Na série
  sintética com queda em 2016-07, BFAST e BFAST Lite acham a quebra em 2016-06
  (última observação antes da queda, convenção do R) em >99% dos pixels.
- Os scripts da ponte são copiados por um alvo próprio do CMake (antes um
  POST_BUILD que só rodava quando o executável era religado).

### 0.5.0 — Fase 2: espaço de trabalho
- **Camadas**: várias séries abertas ao mesmo tempo (File → Add layer, `Ctrl+L`,
  painel Files). O mapa usa a grade da camada **ativa**; as outras são posicionadas
  pelo georreferenciamento (mesmo CRS, sem rotação) — camadas incompatíveis
  aparecem só quando ativas, com o motivo no painel. Cada camada guarda o próprio
  modo, paleta, faixa e data; a data das outras acompanha a da ativa (a mais
  próxima). Trocar a camada ativa preserva a vista geográfica e remapeia os pinos.
- **Painel Layers** sempre visível: ligar/desligar (inclusive a primeira série),
  ordem, opacidade, fechar; resultados do Zeit listados sob a sua série.
- **Gráfico com várias camadas**: "Active layer" ou "All visible layers" (cursor e
  pinos de cada camada, cada uma com o seu formato de marcador e as suas datas);
  colunas correspondentes na tabela de estatísticas.
- **Painel Files**: árvore de pastas listada em segundo plano, só rasters por
  padrão, recentes, abrir/adicionar como camada, seleção múltipla.
- **Painéis destacáveis** para outros monitores (multi-viewports do Dear ImGui).
- Painel "Layer" renomeado para **Display** (configurações da camada ativa); novo
  layout padrão (arquivo `layout-0.5.ini`).
- `--selftest-ui A B`: percorre o fluxo de camadas numa **janela invisível** e
  confere alinhamento, séries das duas camadas, pixels do mapa (camada visível,
  oculta, todas ocultas), troca da ativa e fechamento — sem mexer no mouse.
- Flag do OpenGL para macOS e seção de portabilidade neste arquivo.

### 0.4.0 — Fase 1: Zeit no tsv
- **Runtime Python privado** (`runtime\`): Python 3.12 embeddable + Zeit 0.25.0
  (wheel do PyPI, `--no-deps`) + dependências fixadas, sem PyTorch; montado por
  `tools/build_zeit_runtime.py` (testes removidos: −102 MB).
- **Ponte** `zeit_bridge/tsv_zeit_bridge.py` (hoje `janus_zeit_bridge.py`) no repositório do tsv (o Zeit não foi
  alterado): `serve` (lista de ferramentas + chamadas por pixel, JSON por linha)
  e `job` (processo descartável por execução em raster, com progresso; cancelar
  = encerrar o processo).
- tsv: cliente com processos sem janela, herdando só os handles necessários e
  com ambiente limpo; inicia o Zeit em segundo plano ao abrir uma série.
- Menu **Tools** gerado da lista enviada pela ponte; janela da ferramenta com
  formulário, checagem de aplicabilidade, ajuste no gráfico e execução no raster
  (imagem inteira, área visível ou ROI).
- **LandTrendr**: segmentos desenhados sobre as séries do cursor, pinos e ROI, com
  as linhas do modelo na tabela de estatísticas; no raster, 7 mapas (ano, magnitude,
  duração, pré/pós, taxa, DSNR) carregados como camadas por cima do mapa, com
  paleta, faixa e opacidade próprias.
- Painel **Tasks** (progresso, cancelar, abrir pasta, log do Zeit).
- **Zoom out limitado ao extent** da imagem.
- `--selftest-zeit` (caminho completo sem janela) e opções de desenvolvedor
  `--zeit-python` / `--zeit-bridge`.
- Instalador com o runtime (122,6 MB), aquecimento do Zeit e checagem de pasta
  longa; testado instalando e rodando sem Python/conda/GDAL no PATH.

### 0.3.0 — Fase 0: tsv
- Projeto migrado de `rs_gui` para **tsv** (repositório `sacridini/tsv`).
- Interface, CLI, instalador e código-fonte traduzidos para o inglês.
- README completo; este IDEIAS.md.
- Abertura medida (`--measure-startup`) e otimizada: leitura de metadados em
  segundo plano (primeiro quadro ~150 ms mesmo abrindo um cubo).
- Tendência da ROI só é desenhada com a ROI completa; ROI calculada em ordem cronológica.

### 0.2.x — rs_gui (antes da migração)
- Cubo na GPU (overview em array de texturas) com cache em disco.
- Estatísticas temporais por pixel em shader; 10 modos de mapa; paletas; histograma.
- Tiles de detalhe em resolução real com cache LRU na GPU.
- Série exata no cursor (cancelável), pinos, ROI com p10–p90.
- Estatísticas: OLS, Sen's slope, Mann-Kendall; CSV.
- Gráfico com estilos (linhas, pontos, hastes, degraus), anomalia, z-score, tendência OLS/Sen.
- Detecção de HD; leitura sequencial; adiamento de leituras aleatórias.
- Instalador (Inno Setup), ícone, lançador de console, DLLs do GDAL empacotadas.
