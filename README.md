# Projeto Enxame — nó participante e extensão VS Code

Este repositório público contém **apenas o necessário para instalar e executar o nó participante do Projeto Enxame no Windows** e instalar a **extensão do VS Code**. O coordenador, o painel web e os documentos internos do projeto ficam no repositório privado.

## Conteúdo

- `install-node.bat`, `uninstall-node.bat`, `start-node.bat`
- `scripts/install_node.py`, `scripts/uninstall_node.py`
- `src/enxame/` — somente os módulos usados pelo nó (`node_agent`, `models`, `workspace_tools`, `ollama_adapter`, `model_config` e `training`)
- `requirements.txt`
- `node.example.json` (sem caminhos locais)
- `extensions/vscode/enxame-agent-0.1.0.vsix` — extensão do VS Code
- `INSTALAR.txt`

## Requisitos

- Windows 10/11
- Python 3.12 disponível no comando `python`
- Internet para instalar as dependências

## 1. Instalar o nó

1. Baixe este repositório (ou o zip em [enxame.osmano.com.br](https://enxame.osmano.com.br/)) e extraia em uma pasta, por exemplo `C:\EnxameNode`.
2. Abra o Prompt de Comando na pasta e instale as dependências:

   ```bat
   python -m pip install -r requirements.txt
   ```

   Para nós que vão treinar ou inferir modelos, instale também:

   ```bat
   python -m pip install torch transformers
   ```

3. Instale o nó:

   ```bat
   install-node.bat --coordinator-url https://enxame.osmano.com.br --node-id meu-no
   ```

   Escolha papéis específicos se quiser:

   ```bat
   install-node.bat --coordinator-url https://enxame.osmano.com.br --roles storage,training --max-concurrent-tasks 1
   ```

4. O instalador cria o início automático e informa o painel local (padrão `http://127.0.0.1:8787/`).

5. Para remover o nó:

   ```bat
   uninstall-node.bat
   ```

## 2. Instalar a extensão do VS Code

O arquivo da extensão está em `extensions/vscode/enxame-agent-0.1.0.vsix`. Com o VS Code instalado, execute na pasta do pacote:

```bat
code --install-extension extensions\vscode\enxame-agent-0.1.0.vsix
```

Depois recarregue o VS Code e use `Ctrl+Shift+P` → comandos `Enxame: ...`.

A extensão conversa somente com o daemon local em `http://127.0.0.1:8787` (configurável), não acessa o coordenador diretamente e não guarda token. O nó precisa ter o papel `agent` e o modelo Ollama disponível.

## Observações

- O coordenador público em `https://enxame.osmano.com.br` está em implantação (P-11). Enquanto ele não estiver ativo, use um coordenador local com `--coordinator-url http://127.0.0.1:8000`.
- Nenhuma senha do coordenador é necessária para registrar o nó.
- O arquivo `node.json` é criado pelo instalador na pasta de instalação e não faz parte deste repositório.
- Veja também `INSTALAR.txt`.
