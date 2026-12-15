export type Rows = number[][] | Float64Array;
export class Model {
  constructor(estimator: string, params?: Record<string, number | string | boolean | null>);
  static load(file: string, key?: Buffer): Model;
  fit(x: Rows, y: ArrayLike<number>, rows?: number): this;
  predict(x: Rows, rows?: number): Float64Array;
  predictProba(x: Rows, rows?: number): Float64Array;
  predictAsync(x: Rows, rows?: number): Promise<Float64Array>;
  predictProbaAsync(x: Rows, rows?: number): Promise<Float64Array>;
  save(file: string, key?: Buffer): void;
  info(): Record<string, unknown>;
}
export function estimators(): string[];
export function version(): string;
