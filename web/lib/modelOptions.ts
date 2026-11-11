const NAMES: Record<string,string> = {
  auto:"Auto (router chooses)",
  "openrouter/meta/muse-spark-1.3":"Muse Spark 1.3 (OpenRouter)",
  "google/gemini-3.8-flash":"Gemini 3.8 Flash (Google)",
  "google/gemini-4-argon":"Gemini 4 Argon (Google)",
  "anthropic/claude-opus-5":"Claude Opus 5",
  "anthropic/claude-sonnet-5-5":"Claude Sonnet 5.5",
  "anthropic/claude-sonnet-4-6":"Claude Sonnet 4.6",
  sonnet:"Sonnet",opus:"Opus",haiku:"Haiku",opusplan:"Opus Plan",
};
const PROVIDERS: Record<string,string> = {
  anthropic:"Anthropic",openai:"OpenAI",gemini:"Gemini",google:"Gemini",openrouter:"OpenRouter",
};
const title = (part:string) => part === "gpt" ? "GPT" : part.charAt(0).toUpperCase()+part.slice(1);

export const modelLabel = (model:string):string => (Object.hasOwn(NAMES,model) ? NAMES[model] : undefined)
  ?? model.slice(model.indexOf("/")+1).replace(/(\d)-(\d)(?=-|$)/g,"$1.$2")
    .split(/[-_]/).map(title).join(" ");

export type ModelOptionGroup = {label:string|null;models:string[]};

export function modelOptionGroups(models:readonly string[]):ModelOptionGroup[] {
  const plain=models.filter(model=>!model.includes("/")).sort((a,b)=>Number(b==="auto")-Number(a==="auto"));
  const grouped=new Map<string,string[]>();
  for(const model of models){
    if(!model.includes("/")) continue;
    const provider=model.split("/",1)[0];
    const label=(Object.hasOwn(PROVIDERS,provider) ? PROVIDERS[provider] : undefined) ?? title(provider);
    const group=grouped.get(label) ?? [];
    group.push(model);grouped.set(label,group);
  }
  return [
    ...(plain.length ? [{label:null,models:plain}] : []),
    ...[...grouped.entries()].sort(([a],[b])=>a.localeCompare(b)).map(([label,items])=>({label,models:items})),
  ];
}
