export interface SliceStackOptions { textures?: string[]; onError?: (error: Error) => void; }
export interface SliceStackController { setSpread(v:number):void; setOpacity(v:number):void; setZoom(v:number):void; reset():void; dispose():void; }
export function mountSliceStack(canvas:HTMLCanvasElement,options?:SliceStackOptions):Promise<SliceStackController>;
