import { PI_AVAILABLE_MODELS, catalogModelForRequest, type DeepBackend, type ThinkingLevel } from "./config";
import type {DeepModels} from "./deepModels";

export type BattleVariant = {
  // Optional for saved battles from before deep-only mode.
  backend?: DeepBackend | "claude_native";
  model: string;
  thinkingLevel?: ThinkingLevel;
};

export const BATTLE_VARIANTS: BattleVariant[] = [
  ...["sonnet", "opus", "haiku"].map(model => ({ backend: "claude_code" as const, model })),
  ...PI_AVAILABLE_MODELS.map(model => ({ backend: "pi" as const, model })),
];

export const variantLabel = (v: BattleVariant): string => {
  const model = v.model.replace("gemini-", "").replace("-preview", "");
  return v.backend ? `${v.backend} · ${model}` : `${model}${v.thinkingLevel ? ` · ${v.thinkingLevel}` : ""}`;
};

export const pickTwoRandomVariants = (served?:DeepModels): [BattleVariant, BattleVariant] => {
  const pool=served ? BATTLE_VARIANTS.flatMap(variant=>{
    const models=served[variant.backend as DeepBackend] ?? [];
    const canonical=catalogModelForRequest(variant.model);
    const model=models.includes(variant.model) ? variant.model
      : canonical ? models.find(candidate=>catalogModelForRequest(candidate) === canonical) : undefined;
    return model ? [{...variant,model}] : [];
  }) : BATTLE_VARIANTS;
  if(pool.length<2) throw new Error("Two served battle models are required");
  const index = Math.floor(Math.random() * pool.length);
  const offset = 1 + Math.floor(Math.random() * (pool.length - 1));
  return [pool[index], pool[(index + offset) % pool.length]];
};
