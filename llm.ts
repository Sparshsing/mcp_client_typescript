import { createOpenAI } from '@ai-sdk/openai';
import { generateText, tool, stepCountIs, ModelMessage } from 'ai';
import dotenv from "dotenv";
import { z } from 'zod';

dotenv.config();


// Define Model
import { createOpenAICompatible } from '@ai-sdk/openai-compatible';
const openai = createOpenAICompatible({
  name: 'gemini',
  baseURL: "https://generativelanguage.googleapis.com/v1beta/openai/",
  apiKey: process.env.GEMINI_API_KEY
});
const llm = openai('gemini-2.5-flash')

// const openai = createOpenAICompatible({
//   name: 'gpt-oss',
//   baseURL: "http://localhost:1234/v1",
//   apiKey: "lmstudio"
// });
// const llm = openai('openai/gpt-oss-20b')

// import { createGoogleGenerativeAI } from "@ai-sdk/google";
// const google = createGoogleGenerativeAI({
//   apiKey: process.env.GEMINI_API_KEY || process.env.GOOGLE_GENERATIVE_AI_API_KEY,
// });
// const llm = google('gemini-2.5-flash');


// Generate Response

// const resp = await generateText({
//   model: openai('gemini-2.5-flash'),
//   prompt: 'Who are you in ten words.',
// });

// const resp = await generateText({
//   model: llm,
//   messages: [
//     {role: 'system', content: 'Speak like a 5 year old kid'},
//     {role: 'user', content: 'What 4 multiplied by 8'}
//   ],
// });

const weather_tool = tool({
  description: 'Get the weather in a location',
  inputSchema: z.object({
    location: z.string().describe('The location to get the weather for'),
  }),
  execute: async ({ location }) => ({
    location,
    temperature: 72 + Math.floor(Math.random() * 21) - 10,
  }),
})

const resp = await generateText({
  model: llm,
  tools: {
    weather: weather_tool,
  },
  stopWhen: stepCountIs(5),
  prompt: 'what is the weather in San Francisco?',
});

console.log('resp')
console.log(resp)
