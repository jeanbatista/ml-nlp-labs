# ============================================================
# Lab 14 — Model Context Protocol (MCP)
# Servidor MCP para o Assistente Financeiro de Despesas
# ============================================================
#
# Como rodar:
#   uv run python lab14_mcp/lab14_mcp.py           -> demonstração (cliente MCP real via stdio)
#   uv run python lab14_mcp/lab14_mcp.py --serve   -> apenas sobe o servidor MCP em stdio
#
# Servidor e cliente em terminais separados (transporte HTTP):
#   Terminal 1: uv run python lab14_mcp/lab14_mcp.py --serve-http
#   Terminal 2: uv run python lab14_mcp/lab14_mcp.py --client-http
#
# Observação sobre a versão do SDK:
#   No SDK v1 a classe se chamava FastMCP (from mcp.server.fastmcp import FastMCP).
#   No SDK v2 (usado aqui) ela foi renomeada para MCPServer, com a mesma ideia:
#   decorators @tool, @resource e @prompt que viram capacidades do protocolo.

import asyncio
import json
import sys
from typing import Annotated

from pydantic import Field

from mcp import Client, StdioServerParameters
from mcp.server.mcpserver import MCPServer

# ============================================================
# 1. Configuração e Constantes do Domínio
# ============================================================

# Categorias oficiais do assistente financeiro (conforme Labs 08 e 10)
CATEGORIES = [
    "alimentacao",
    "transporte",
    "moradia",
    "saude",
    "lazer",
]

# Inicializa o servidor MCP com o nome do nosso domínio
mcp_server = MCPServer("AssistenteFinanceiroMCP", log_level="WARNING")


# ============================================================
# 2. Tool MCP (Consulta de Categorias)
# ============================================================
# Tool = ação que o modelo pode decidir executar.
# É a evolução do get_categories do Lab 08: em vez de um dispatcher
# escrito à mão, o servidor publica nome, descrição e JSON Schema
# dos argumentos, e qualquer cliente MCP consegue descobrir e chamar.

@mcp_server.tool(
    name="get_categories",
    description="Retorna a lista de categorias de despesas permitidas no assistente financeiro.",
)
def get_categories_tool(
    apenas_nomes: Annotated[
        bool,
        Field(description="Se True, retorna apenas a lista de nomes das categorias."),
    ] = True,
) -> dict:
    """Tool MCP que expõe a consulta de categorias para o cliente/LLM."""
    if apenas_nomes:
        return {
            "status": "sucesso",
            "quantidade": len(CATEGORIES),
            "categorias": CATEGORIES,
        }

    detalhes = {cat: f"Categoria para lançamentos de {cat}" for cat in CATEGORIES}
    return {
        "status": "sucesso",
        "quantidade": len(CATEGORIES),
        "categorias_detalhadas": detalhes,
    }


# ============================================================
# 3. Resource MCP (Política de Categorias)
# ============================================================
# Resource = dado de leitura, endereçado por URI.
# Quem decide quando ler é a aplicação/cliente, não o modelo.

@mcp_server.resource(
    "finance://categories/policy",
    name="PoliticaDeCategorias",
    description="Diretrizes e regras oficiais para classificação de despesas financeiras.",
    mime_type="text/plain",
)
def get_categories_policy_resource() -> str:
    """Resource MCP estático de leitura contendo as regras do domínio."""
    return (
        "POLÍTICA DE CATEGORIAS FINANCEIRAS:\n"
        "1. Toda despesa deve pertencer obrigatoriamente a uma das categorias: "
        f"{', '.join(CATEGORIES)}.\n"
        "2. Relatos ambíguos devem ser consultados antes do registro final.\n"
        "3. Lançamentos com categorias fora da lista serão rejeitados pela validação."
    )


# ============================================================
# 4. Prompt MCP (Template Reutilizável)
# ============================================================
# Prompt = template parametrizado oferecido pelo servidor,
# normalmente escolhido pelo usuário na interface do cliente.

@mcp_server.prompt(
    name="ajuda_classificacao",
    description="Template de prompt para orientar o usuário na escolha de uma categoria.",
)
def ajuda_classificacao_prompt(relato: str) -> str:
    """Prompt parametrizado fornecido pelo servidor MCP para o cliente."""
    return (
        f"O usuário informou a seguinte despesa: '{relato}'.\n"
        f"Consulte as categorias permitidas ({', '.join(CATEGORIES)}) "
        "e sugira a categoria mais adequada justificando a escolha."
    )


# ============================================================
# 5. Cliente MCP — conversa com o servidor pelo protocolo
# ============================================================
# Aqui não chamamos as funções Python diretamente: o cliente sobe
# este mesmo arquivo com --serve como subprocesso e troca mensagens
# JSON-RPC pelo stdin/stdout, exatamente como um host (Claude Desktop,
# IDE, agente) faria.

def mostrar_resultado(resultado) -> None:
    # O resultado da tool chega como conteúdo de texto (JSON serializado)
    dados = json.loads(resultado.content[0].text)
    print(json.dumps(dados, ensure_ascii=False, indent=2))


HTTP_URL = "http://127.0.0.1:8000/mcp"


async def demo_cliente(transporte: str = "stdio") -> None:
    if transporte == "http":
        # Conecta a um servidor que JÁ está rodando (--serve-http)
        alvo = HTTP_URL
    else:
        # stdio: o próprio cliente sobe o servidor como subprocesso
        alvo = StdioServerParameters(
            command=sys.executable,
            args=[__file__, "--serve"],
        )

    async with Client(alvo) as client:
        # 5.1 Chamada da Tool MCP
        print("\n[1] Executando Tool MCP 'get_categories'...")
        resultado = await client.call_tool("get_categories", {"apenas_nomes": True})
        print("Resposta da Tool:")
        mostrar_resultado(resultado)

        # 5.2 Leitura do Resource MCP
        print("\n" + "-" * 60)
        print("[2] Lendo Resource MCP 'finance://categories/policy'...")
        conteudo = await client.read_resource("finance://categories/policy")
        print("Conteúdo do Resource:")
        print(conteudo.contents[0].text)

        # 5.3 Geração do Prompt MCP
        print("\n" + "-" * 60)
        print("[3] Gerando Prompt MCP 'ajuda_classificacao'...")
        prompt = await client.get_prompt(
            "ajuda_classificacao", {"relato": "Almocei no quilo hoje"}
        )
        print("Prompt Formatado:")
        for msg in prompt.messages:
            print(msg.content.text)




# ============================================================
# 6. Execução
# ============================================================

def main() -> None:
    if "--serve" in sys.argv:
        # Em modo stdio, stdout é o canal do protocolo: nada de print aqui.
        mcp_server.run(transport="stdio")
        return

    if "--serve-http" in sys.argv:
        # Em HTTP o servidor é um processo independente, que fica escutando
        # na porta 8000 e aceita vários clientes.
        print(f"Servidor MCP escutando em {HTTP_URL} (Ctrl+C para parar)")
        try:
            mcp_server.run(transport="streamable-http", host="127.0.0.1", port=8000)
        except KeyboardInterrupt:
            print("\nServidor encerrado.")
        return

    transporte = "http" if "--client-http" in sys.argv else "stdio"

    print("=" * 60)
    print("LAB 14 — DEMONSTRAÇÃO E TESTE DAS CAPACIDADES MCP")
    print("=" * 60)
    try:
        asyncio.run(demo_cliente(transporte))
    except Exception as exc:
        if transporte == "http":
            print(f"\nNão foi possível conectar em {HTTP_URL}: {exc!r}")
            print("Suba o servidor antes: uv run python lab14_mcp/lab14_mcp.py --serve-http")
            sys.exit(1)
        raise
    print("\n" + "=" * 60)
    print(f"Servidor MCP 'AssistenteFinanceiroMCP' pronto para conexão via {transporte}.")
    print("=" * 60)


if __name__ == "__main__":
    main()
