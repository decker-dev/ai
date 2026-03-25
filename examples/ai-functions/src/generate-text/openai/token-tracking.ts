import { openai } from '@ai-sdk/openai';
import { generateText, streamText, type LanguageModelUsage } from 'ai';
import { run } from '../../lib/run';
import { print } from '../../lib/print';

/**
 * A simple token usage tracker that accumulates usage across multiple
 * AI SDK calls without modifying the `ai` package.
 */
class TokenTracker {
  private usage: LanguageModelUsage = {
    inputTokens: 0,
    inputTokenDetails: {
      noCacheTokens: undefined,
      cacheReadTokens: undefined,
      cacheWriteTokens: undefined,
    },
    outputTokens: 0,
    outputTokenDetails: {
      textTokens: undefined,
      reasoningTokens: undefined,
    },
    totalTokens: 0,
  };

  private callCount = 0;

  /**
   * Add usage from a single call to the running total.
   */
  track(usage: LanguageModelUsage): void {
    this.callCount++;
    this.usage = {
      inputTokens: add(this.usage.inputTokens, usage.inputTokens),
      inputTokenDetails: {
        noCacheTokens: add(
          this.usage.inputTokenDetails?.noCacheTokens,
          usage.inputTokenDetails?.noCacheTokens,
        ),
        cacheReadTokens: add(
          this.usage.inputTokenDetails?.cacheReadTokens,
          usage.inputTokenDetails?.cacheReadTokens,
        ),
        cacheWriteTokens: add(
          this.usage.inputTokenDetails?.cacheWriteTokens,
          usage.inputTokenDetails?.cacheWriteTokens,
        ),
      },
      outputTokens: add(this.usage.outputTokens, usage.outputTokens),
      outputTokenDetails: {
        textTokens: add(
          this.usage.outputTokenDetails?.textTokens,
          usage.outputTokenDetails?.textTokens,
        ),
        reasoningTokens: add(
          this.usage.outputTokenDetails?.reasoningTokens,
          usage.outputTokenDetails?.reasoningTokens,
        ),
      },
      totalTokens: add(this.usage.totalTokens, usage.totalTokens),
    };
  }

  /**
   * Get the accumulated usage across all tracked calls.
   */
  getTotalUsage(): LanguageModelUsage {
    return { ...this.usage };
  }

  /**
   * Get the number of calls tracked.
   */
  getCallCount(): number {
    return this.callCount;
  }

  /**
   * Reset the tracker to zero.
   */
  reset(): void {
    this.callCount = 0;
    this.usage = {
      inputTokens: 0,
      inputTokenDetails: {
        noCacheTokens: undefined,
        cacheReadTokens: undefined,
        cacheWriteTokens: undefined,
      },
      outputTokens: 0,
      outputTokenDetails: {
        textTokens: undefined,
        reasoningTokens: undefined,
      },
      totalTokens: 0,
    };
  }
}

function add(
  a: number | undefined,
  b: number | undefined,
): number | undefined {
  if (a == null && b == null) return undefined;
  return (a ?? 0) + (b ?? 0);
}

// ── Example usage ──────────────────────────────────────────────────

run(async () => {
  const tracker = new TokenTracker();
  const model = openai('gpt-5-nano');

  // 1) generateText — usage is available synchronously on the result
  const genResult = await generateText({
    model,
    prompt: 'What is the capital of France? Reply in one sentence.',
    maxRetries: 0,
  });

  tracker.track(genResult.totalUsage);
  print('generateText usage:', genResult.totalUsage);

  // 2) streamText — usage is a promise resolved after the stream ends
  const streamResult = streamText({
    model,
    prompt: 'What is the capital of Germany? Reply in one sentence.',
    maxRetries: 0,
  });

  // Consume the stream (required to finalize usage)
  for await (const _chunk of streamResult.textStream) {
    // process chunks as needed
  }

  const streamUsage = await streamResult.totalUsage;
  tracker.track(streamUsage);
  print('streamText usage:', streamUsage);

  // 3) generateText with tools (multi-step) — totalUsage aggregates all steps
  const toolResult = await generateText({
    model,
    prompt: 'What is 2 + 2? Use the calculator tool, then answer.',
    maxRetries: 0,
    tools: {
      calculator: {
        description: 'Calculate a math expression',
        parameters: {
          type: 'object' as const,
          properties: {
            expression: { type: 'string', description: 'Math expression' },
          },
          required: ['expression'],
        },
        execute: async ({ expression }: { expression: string }) => {
          return { result: eval(expression) };
        },
      },
    },
    maxSteps: 3,
  });

  tracker.track(toolResult.totalUsage);
  print('generateText (multi-step) usage:', toolResult.totalUsage);

  // ── Summary ──────────────────────────────────────────────────────
  console.log('\n=== Token Tracking Summary ===');
  print('Total calls:', tracker.getCallCount());
  print('Accumulated usage:', tracker.getTotalUsage());
});
