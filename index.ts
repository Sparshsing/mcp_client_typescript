// import { Anthropic } from "@anthropic-ai/sdk";
// import {
//   MessageParam,
//   Tool,
// } from "@anthropic-ai/sdk/resources/messages/messages.mjs";



import { generateText, tool, jsonSchema, stepCountIs, type ToolSet, type ModelMessage, type LanguageModel} from "ai";
import { createOpenAI } from "@ai-sdk/openai";
import { createOpenAICompatible } from '@ai-sdk/openai-compatible';
import { createGoogleGenerativeAI } from "@ai-sdk/google";
import { createAnthropic } from "@ai-sdk/anthropic";

import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import type { CallToolResult, CompatibilityCallToolResult } from "@modelcontextprotocol/sdk/types.js";
import readline from "readline/promises";

import dotenv from "dotenv";

dotenv.config(); // load environment variables from .env

class MCPClient {
  private mcp: Client;
  private transport: StdioClientTransport | null = null;
  private tools: ToolSet = {};
  private provider: "openai-like" | "openai" | "google" | "anthropic";
  private modelName: string;
  private model: LanguageModel;

  constructor() {
    this.mcp = new Client({ name: "mcp-client-cli", version: "1.0.0" });
    this.provider = (process.env.LLM_PROVIDER || "openai-like").toLowerCase() as
      | "openai-like"
      | "openai"
      | "google"
      | "anthropic";
    this.modelName = process.env.LLM_MODEL || this.getDefaultModel(this.provider);
    this.model = this.getModel()
  }

  private getDefaultModel(provider: "openai-like" | "openai" | "google" | "anthropic") {
    if (provider === "openai-like") return "gemini-2.5-flash";
    if (provider === "openai") return "gpt-4o-mini";
    if (provider === "google") return "gemini-2.5-flash";
    if (provider === "anthropic") return "claude-sonnet-4-20250514";
    throw new Error(`Unexpected provider: ${provider}`);
  }

  private getModel() {
    if (this.provider === "openai-like") {
      const openaiLike = createOpenAICompatible({
        name: 'gemini',
        baseURL: "https://generativelanguage.googleapis.com/v1beta/openai/",
        apiKey: process.env.GEMINI_API_KEY
      });
      return openaiLike(this.modelName);
    }
    if (this.provider === "openai") {
      const openai = createOpenAI({ apiKey: process.env.OPENAI_API_KEY });
      return openai(this.modelName);
    }
    if (this.provider === "google") {
      const google = createGoogleGenerativeAI({
        apiKey: process.env.GEMINI_API_KEY || process.env.GOOGLE_GENERATIVE_AI_API_KEY,
      });
      return google(this.modelName);
    }
    if (this.provider === "anthropic") {
      const anthropic = createAnthropic({ apiKey: process.env.ANTHROPIC_API_KEY });
      return anthropic(this.modelName);
    }
    throw new Error(`Unexpected provider: ${this.provider}`);
  }

  async connectToServer(serverScriptPath: string) {
    /**
     * Connect to an MCP server
     *
     * @param serverScriptPath - Path to the server script (.py or .js)
     */
    try {
      // Determine script type and appropriate command
      const isJs = serverScriptPath.endsWith(".js");
      const isPy = serverScriptPath.endsWith(".py");
      if (!isJs && !isPy) {
        throw new Error("Server script must be a .js or .py file");
      }
      const command = isPy
        ? process.platform === "win32"
          ? "python"
          : "python3"
        : process.execPath;

      // Initialize transport and connect to server
      this.transport = new StdioClientTransport({
        command,
        args: [serverScriptPath],
      });
      this.mcp.connect(this.transport);

      // List available tools and build AI SDK tools map
      const { tools } = await this.mcp.listTools();
      this.tools = tools.reduce((acc, t) => {
        acc[t.name] = tool({
          description: t.description || "",
          inputSchema: jsonSchema(t.inputSchema as any),
          // execute: async (args: Record<string, any>) => {
          //   return await this.mcp.callTool({ name: t.name, arguments: args });
          // },
        });
        return acc;
      }, {} as ToolSet);
      console.log(
        "Connected to server with tools:",
        Object.keys(this.tools),
      );
    } catch (e) {
      console.log("Failed to connect to MCP server: ", e);
      throw e;
    }
  }

  async processQuery(query: string) {
    /**
     * Process a query using Claude and available tools
     *
     * @param query - The user's input query
     * @returns Processed response as a string
     */
    const messages: ModelMessage[] = [
      {
        role: "user",
        content: query,
      },
    ];

    // Initial Claude API call
    let initialResponse: Awaited<ReturnType<typeof generateText>>;
    try {
      initialResponse = await generateText({
        model: this.model,
        messages: messages,
        tools: this.tools,
        // onStepFinish({ text, toolCalls, toolResults, finishReason, usage }) {
        //   // your own logic, e.g. for saving the chat history or recording usage
        // },
        // stopWhen: stepCountIs(5),
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      console.error("Error during generateText:", err);
      return `Error generating response: ${message}`;
    }

    // if tools do not contain exec definition, then we need below logic.

    // Process response and handle tool calls
    const finalText = [];
    const toolResults = [];

    for (const content of initialResponse.content) {
      if (content.type === "text") {
        finalText.push(content.text);
      } else if (content.type === "tool-call") {

        messages.push({
          role: "assistant",
          content: [{
            type: content.type, 
            toolCallId: content.toolCallId, 
            toolName: content.toolName, 
            input: content.input }] ,
        });

        // Execute tool call
        const toolName = content.toolName;
        const toolArgs = content.input as { [x: string]: unknown } | undefined;

        const result = (await this.mcp.callTool({
          name: toolName,
          arguments: toolArgs,
        })) as CallToolResult | CompatibilityCallToolResult;
        toolResults.push(result);
        finalText.push(
          `[Calling tool ${toolName} with args ${JSON.stringify(toolArgs)}]`,
        );

        // Continue conversation with tool results
        const toolText = ((result as CallToolResult).content as Array<{ type: string; text: string }>).map(p => p.text).join('\n');
        messages.push({
          role: "tool",
          content: [{
            type: 'tool-result', 
            toolCallId: content.toolCallId, 
            toolName: toolName, 
            output: { type: 'text', value: toolText } }] ,
        });


        let followupResponse: Awaited<ReturnType<typeof generateText>>;
        try {
          followupResponse = await generateText({
            model: this.model,
            messages: messages,
            // tools: this.tools,
          });
        } catch (err) {
          const message = err instanceof Error ? err.message : String(err);
          console.error("Error during follow-up generateText:", err);
          finalText.push(`Error generating follow-up response: ${message}`);
          continue;
        }

        finalText.push(
          followupResponse.content[0].type === "text" ? followupResponse.content[0].text : "",
        );
      }
    }

    return finalText.join("\n");
  }

  async chatLoop() {
    /**
     * Run an interactive chat loop
     */
    const rl = readline.createInterface({
      input: process.stdin,
      output: process.stdout,
    });

    try {
      console.log("\nMCP Client Started!");
      console.log("Type your queries or 'quit' to exit.");

      while (true) {
        const message = await rl.question("\nQuery: ");
        if (message.toLowerCase() === "quit") {
          break;
        }
        const response = await this.processQuery(message);
        console.log("\n" + response);
      }
    } finally {
      rl.close();
    }
  }

  async cleanup() {
    /**
     * Clean up resources
     */
    await this.mcp.close();
  }

}

async function main() {
  if (process.argv.length < 3) {
    console.log("Usage: node build/index.js <path_to_server_script>");
    return;
  }
  const mcpClient = new MCPClient();
  try {
    console.log('server path:', process.argv[2]);
    await mcpClient.connectToServer(process.argv[2]);
    console.log('Connected to server. Quiting');
    // return;
    await mcpClient.chatLoop();
  } finally {
    await mcpClient.cleanup();
    process.exit(0);
  }
}

main();