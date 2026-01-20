import { loggerService } from '@logger'
import { getProviderByModel, getQuickModel, getDefaultModel, getDefaultAssistant, DEFAULT_ASSISTANT_SETTINGS } from '@renderer/services/AssistantService'
import { hasApiKey, getRotatedApiKey } from '@renderer/services/ApiService'
import AiProviderNew from '@renderer/aiCore/index_new'
import type { MCPTool, Assistant } from '@renderer/types'
import type { Chunk } from '@renderer/types/chunk'
import { ChunkType } from '@renderer/types/chunk'
import { NoOutputGeneratedError } from 'ai'

const logger = loggerService.withContext('ToolIntentClassifier')

/**
 * Classifies which tools are relevant based on user message using a Flash model.
 * Returns array of tool IDs that should be loaded.
 * 
 * @param userMessage - The user's message to analyze
 * @param availableTools - All available MCP tools
 * @returns Array of tool IDs that are relevant, or empty array on error
 */
export async function classifyToolIntent(
  userMessage: string,
  availableTools: MCPTool[]
): Promise<string[]> {
  logger.info('Starting tool intent classification', {
    userMessage: userMessage.substring(0, 100),
    toolCount: availableTools.length
  })

  if (!userMessage || !userMessage.trim()) {
    logger.warn('Empty user message provided, returning empty tool list')
    return []
  }

  if (!availableTools || availableTools.length === 0) {
    logger.warn('No available tools provided, returning empty tool list')
    return []
  }

  // Get quick model (Flash model) for classification
  const quickModel = getQuickModel() || getDefaultModel()
  if (!quickModel) {
    logger.error('No quick model available for tool classification')
    return []
  }

  logger.info('Using quick model for classification', {
    modelId: quickModel.id,
    modelName: quickModel.name,
    provider: quickModel.provider,
    note: 'If this model fails to generate output, no tools will be loaded (as per user requirement)'
  })

  const provider = getProviderByModel(quickModel)
  if (!hasApiKey(provider)) {
    logger.error('No API key available for tool classification', {
      providerId: provider.id,
      hasApiKey: !!provider.apiKey
    })
    return []
  }

  // Apply API key rotation
  const providerWithRotatedKey = {
    ...provider,
    apiKey: getRotatedApiKey(provider)
  }

  try {
    // Prepare tool list (just names as requested)
    const toolNamesString = availableTools.map((tool) => tool.name).join(', ')
    
    logger.debug('Prepared tool names for classification', {
      toolNamesCount: toolNamesString.split(', ').length,
      toolNamesPreview: toolNamesString.substring(0, 200)
    })
    
    // Create classification prompt
    const classificationPrompt = `You are a tool classifier. Analyze the user's message and identify which tools from the available list are relevant.

User message: "${userMessage}"

Available tools: ${toolNamesString}

Instructions:
- Match tool names to the user's intent (e.g., "task" matches tools with "task" in the name)
- Be inclusive - if the user mentions "tasks", include ALL task-related tools
- Return tool names EXACTLY as they appear in the list above
- Return ONLY a JSON array of tool names, no explanation

Examples:
- User: "add a task" → ["create_task", "list_tasks"] (if those tools exist)
- User: "check my calendar" → ["get_events", "list_calendars"] (if those tools exist)
- User: "send email" → ["send_gmail_message"] (if that tool exists)

Return format: JSON array only, e.g. ["tool_name_1", "tool_name_2"]`

    const AI = new AiProviderNew(quickModel, providerWithRotatedKey)
  const defaultAssistant = getDefaultAssistant()
  const assistant: Assistant = {
    ...defaultAssistant,
    id: 'tool-classifier',
    name: 'Tool Classifier',
    model: quickModel,
    defaultModel: quickModel,
    settings: {
      ...DEFAULT_ASSISTANT_SETTINGS,
      streamOutput: false,
      reasoning_effort: undefined,
      qwenThinkMode: false,
      defaultModel: quickModel
    }
  }
  
  logger.debug('Assistant configuration for classification', {
    assistantId: assistant.id,
    modelId: assistant.model?.id,
    hasModel: !!assistant.model,
    settingsStreamOutput: assistant.settings?.streamOutput
  })

    // Create timeout promise (5 seconds - increased from 3s for slower models)
    const timeoutPromise = new Promise<string>((_, reject) => {
      setTimeout(() => reject(new Error('Tool classification timeout')), 5000)
    })

    // Make classification call with timeout
    // Use onChunk to accumulate text (like TranslateService) to handle stream properly
    let accumulatedText = ''
    const classificationPromise = (async () => {
      try {
        logger.debug('Calling Flash model for classification', {
          modelId: quickModel.id,
          promptLength: classificationPrompt.length
        })
        
        const result = await AI.completions(
          quickModel.id,
          {
            system: 'You are a tool classifier. Return only a JSON array of relevant tool names.',
            prompt: classificationPrompt
          },
          {
            streamOutput: false,
            enableReasoning: false,
            isPromptToolUse: false,
            isSupportedToolUse: false,
            isImageGenerationEndpoint: false,
            enableWebSearch: false,
            enableGenerateImage: false,
            enableUrlContext: false,
            mcpTools: [],
            assistant,
            callType: 'tool-classification',
            onChunk: (chunk: Chunk) => {
              // Accumulate text from chunks (like TranslateService does)
              if (chunk.type === ChunkType.TEXT_DELTA || chunk.type === ChunkType.TEXT_COMPLETE) {
                accumulatedText += chunk.text
              }
            }
          }
        )
        
        logger.debug('Flash model call completed', {
          hasResult: !!result,
          hasGetText: typeof result.getText === 'function',
          accumulatedTextLength: accumulatedText.length
        })
        
        // Try to get text from result, but fall back to accumulated text
        let text = ''
        try {
          text = result.getText() || accumulatedText
        } catch (error: any) {
          // If getText() throws NoOutputGeneratedError, use accumulated text
          if (error?.name === 'AI_NoOutputGeneratedError' || error?.message?.includes('No output generated')) {
            logger.warn('getText() threw NoOutputGeneratedError, using accumulated text', {
              accumulatedTextLength: accumulatedText.length
            })
            text = accumulatedText
          } else {
            throw error
          }
        }
        
        logger.debug('Got text from Flash model', {
          textLength: text?.length || 0,
          textPreview: text?.substring(0, 200)
        })
        
        if (!text || text.trim() === '') {
          logger.warn('Flash model returned empty text', {
            hasGetText: typeof result.getText === 'function',
            accumulatedTextLength: accumulatedText.length
          })
          throw new Error('No output generated from Flash model')
        }
        return text.trim()
      } catch (error) {
        // Handle NoOutputGeneratedError - if we have accumulated text, use it
        // Otherwise, this means the model generated no output, so return empty string
        if (NoOutputGeneratedError.isInstance(error)) {
          if (accumulatedText.trim()) {
            logger.info('Using accumulated text despite NoOutputGeneratedError', {
              accumulatedTextLength: accumulatedText.length
            })
            return accumulatedText.trim()
          } else {
            logger.warn('Flash model generated no output (NoOutputGeneratedError)', {
              modelId: quickModel.id,
              providerId: provider.id
            })
            // Return empty string to indicate no tools found (will be handled by caller)
            return ''
          }
        }
        logger.error('Error in classification promise', error as Error, {
          errorName: error instanceof Error ? error.name : 'Unknown',
          errorMessage: error instanceof Error ? error.message : String(error),
          errorStack: error instanceof Error ? error.stack : undefined,
          accumulatedTextLength: accumulatedText.length
        })
        throw error
      }
    })()

    let responseText: string
    try {
      responseText = await Promise.race([classificationPromise, timeoutPromise])
    } catch (error) {
      // If it's a NoOutputGeneratedError or timeout, return empty array (no tools)
      if (NoOutputGeneratedError.isInstance(error)) {
        logger.warn('Tool classification failed - Flash model generated no output', {
          errorType: 'NoOutputGeneratedError',
          modelId: quickModel.id,
          modelName: quickModel.name,
          provider: quickModel.provider
        })
        return []
      }
      if (error instanceof Error && error.message.includes('timeout')) {
        logger.warn('Tool classification failed - Flash model timed out (5s)', {
          errorType: 'timeout',
          modelId: quickModel.id,
          modelName: quickModel.name,
          provider: quickModel.provider,
          note: 'Model took longer than 5 seconds to respond. Consider using a faster model or increasing timeout.'
        })
        return []
      }
      throw error
    }

    logger.debug('Flash model classification response', {
      responseLength: responseText.length,
      responsePreview: responseText.substring(0, 500)
    })
    
    // If response is empty, return empty array (no tools found)
    if (!responseText || responseText.trim() === '') {
      logger.info('Flash model returned empty response - no tools identified')
      return []
    }

    // Parse JSON response
    let toolNames: string[] = []
    try {
      // Try to extract JSON array from response (handle cases where model adds explanation)
      const jsonMatch = responseText.match(/\[.*?\]/s)
      if (jsonMatch) {
        toolNames = JSON.parse(jsonMatch[0])
        logger.debug('Extracted JSON array from response', { toolNames })
      } else {
        // If no array found, try parsing entire response
        toolNames = JSON.parse(responseText)
        logger.debug('Parsed entire response as JSON', { toolNames })
      }

      // Validate it's an array of strings
      if (!Array.isArray(toolNames)) {
        logger.warn('Classification response is not an array, returning empty list', {
          responseType: typeof toolNames,
          response: toolNames
        })
        return []
      }

      toolNames = toolNames.filter((name) => typeof name === 'string')
      logger.debug('Filtered tool names to strings only', { toolNames })
    } catch (parseError) {
      logger.error('Failed to parse classification response', parseError as Error, {
        responseText: responseText.substring(0, 500)
      })
      return []
    }

    // Map tool names to tool IDs (tool.id includes server suffix)
    const toolIdMap = new Map<string, string>()
    availableTools.forEach((tool) => {
      toolIdMap.set(tool.name, tool.id)
    })

    const relevantToolIds = toolNames
      .map((name) => toolIdMap.get(name))
      .filter((id): id is string => !!id)

    logger.info(`Tool classification result: ${relevantToolIds.length} relevant tools out of ${availableTools.length} total`)
    return relevantToolIds
  } catch (error) {
    logger.error('Tool classification failed', error as Error)
    // Return empty array on any error (as requested)
    return []
  }
}
