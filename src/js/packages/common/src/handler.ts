import { ArtifactSource } from "./artifact.js";
import { DtypesManager } from "./dtypes.js";
import { InvalidArtifactFileError, UnsupportedVariantError } from "./errors.js";
import { JSONIO, Manifest, ModelIO, NDJSONIO, OpInstanceConfig } from "./interfaces.js";
import { ArrayDType, NDArray } from "./ndarray.js";
import { NDContainer } from "./ndcontainer.js";
import { ConcreteOp } from "./ops/base.js";
import Registry from "./registry.js";
import { SPEC_VERSION } from "./spec.js";
import { BaseVariant, ConcreteVariant } from "./variants/base.js";
import { Pipeline, validatePipeline } from "./variants/pipeline.js";

export type DynamicAttributes = Record<string, string>;
export type Inputs = Record<string, unknown>;
export type Outputs = Record<string, unknown>;

export interface HandlerConfig {
    operators: Record<string, ConcreteOp>;
}

type VariantValidator = (
    manifest: Manifest,
    ops: OpInstanceConfig[],
    variantConfig: Record<string, unknown>
) => void;

const VARIANTS: Record<string, { validate: VariantValidator; runtime: ConcreteVariant }> = {
    pipeline: { validate: validatePipeline, runtime: Pipeline },
};

/**
 * Validates the declarations of a known variant. An unknown variant is left alone: Core-level
 * reading stays available, and execution reports the variant as unsupported.
 */
export function validateVariantDeclarations(
    manifest: Manifest,
    ops: OpInstanceConfig[],
    variantConfig: Record<string, unknown>
): void {
    VARIANTS[manifest.variant]?.validate(manifest, ops, variantConfig);
}

function parseSpecVersion(version: unknown): number[] | null {
    const match = typeof version === "string" && version.match(/^([0-9]+)\.([0-9]+)\.([0-9]+)$/);
    return match ? match.slice(1).map(Number) : null;
}

function warnIfNewerSpec(manifest: Manifest): void {
    const declared = parseSpecVersion(manifest.spec_version);
    const supported = parseSpecVersion(SPEC_VERSION);
    if (!declared || !supported) {
        return;
    }
    const firstDifference = declared
        .map((part, index) => part - supported[index])
        .find((difference) => difference !== 0);
    if (firstDifference !== undefined && firstDifference > 0) {
        console.warn(
            `The artifact was written for FNNX spec ${manifest.spec_version}, but this version ` +
                `of fnnx knows ${SPEC_VERSION}. Newer manifest fields may be ignored.`
        );
    }
}

export class LocalHandler {
    private readonly dtypesManager: DtypesManager;
    private readonly variant: string;
    private readonly runtimeVariant: BaseVariant;
    private readonly inputSpecs: Record<string, NDJSONIO | JSONIO>;
    private readonly outputSpecs: Record<string, NDJSONIO | JSONIO>;
    private readonly dynamicAttributeDefaults: DynamicAttributes;

    constructor(
        source: ArtifactSource,
        manifest: Manifest,
        ops: OpInstanceConfig[],
        variantConfig: Record<string, unknown>,
        dtypesManager: DtypesManager,
        handlerConfig: HandlerConfig
    ) {
        warnIfNewerSpec(manifest);
        this.dtypesManager = dtypesManager;
        this.variant = manifest.variant;
        this.inputSpecs = Object.fromEntries(manifest.inputs.map((spec) => [spec.name, spec]));
        this.outputSpecs = Object.fromEntries(manifest.outputs.map((spec) => [spec.name, spec]));
        this.dynamicAttributeDefaults = Object.fromEntries(
            manifest.dynamic_attributes.flatMap((attribute) =>
                typeof attribute.default_value === "string"
                    ? [[attribute.name, attribute.default_value]]
                    : []
            )
        );

        const variantEntry = VARIANTS[this.variant];
        if (!variantEntry) {
            throw new UnsupportedVariantError(this.variant);
        }
        variantEntry.validate(manifest, ops, variantConfig);
        const VariantClass: ConcreteVariant = variantEntry.runtime;
        this.runtimeVariant = new VariantClass(
            source,
            ops,
            variantConfig,
            new Registry(handlerConfig.operators),
            dtypesManager
        );
    }

    warmup(): Promise<BaseVariant> {
        return this.runtimeVariant.warmup();
    }

    private parseArrayDtype(dtype: string): ArrayDType {
        const match = dtype.match(/^Array\[(.+)\]$/);
        if (!match) {
            throw new Error(`Invalid Array dtype format: ${dtype}`);
        }
        const dtypes: Record<string, ArrayDType> = {
            float32: ArrayDType.Float32,
            float64: ArrayDType.Float64,
            int32: ArrayDType.Int32,
            int64: ArrayDType.Int64,
            string: ArrayDType.String,
            bool: ArrayDType.Bool,
        };
        const arrayDtype = dtypes[match[1]];
        if (!arrayDtype) {
            throw new Error(`Unsupported Array dtype: ${match[1]}`);
        }
        return arrayDtype;
    }

    private prepareInputs(inputs: Inputs): Inputs {
        const preparedInputs: Inputs = {};
        for (const [name, input] of Object.entries(inputs)) {
            const spec = this.inputSpecs[name];
            if (!spec) {
                throw new Error(`Unknown input: ${name}`);
            }
            if (spec.content_type === "NDJSON") {
                if (spec.dtype.startsWith("NDContainer[")) {
                    preparedInputs[name] =
                        input instanceof NDContainer
                            ? input
                            : new NDContainer(
                                  input,
                                  spec.dtype,
                                  this.dtypesManager,
                                  spec.shape.length
                              );
                } else if (spec.dtype.startsWith("Array[")) {
                    if (!(input instanceof NDArray)) {
                        throw new Error(`Input ${name} must be an NDArray`);
                    }
                    const expectedDtype = this.parseArrayDtype(spec.dtype);
                    if (input.getDType() !== expectedDtype) {
                        throw new Error(
                            `Input dtype mismatch for ${name}. Expected ${expectedDtype}, got ${input.getDType()}`
                        );
                    }
                    preparedInputs[name] = input;
                } else {
                    throw new Error(`Invalid NDJSON dtype: ${spec.dtype}`);
                }
            } else if (spec.content_type === "JSON") {
                if (this.variant === "pipeline") {
                    throw new Error("Pipeline variant does not support JSON inputs");
                }
                this.dtypesManager.validateJsonSchema(spec.dtype, input);
                preparedInputs[name] = input;
            } else {
                throw new InvalidArtifactFileError(
                    "manifest.json",
                    `input \`${name}\` declares unsupported content type ` +
                        `\`${(spec as ModelIO).content_type}\``
                );
            }
        }
        return preparedInputs;
    }

    private prepareOutputs(outputs: Outputs): Outputs {
        const preparedOutputs: [string, unknown][] = [];
        for (const name of Object.keys(this.outputSpecs)) {
            if (
                !Object.prototype.hasOwnProperty.call(outputs, name) ||
                outputs[name] === undefined
            ) {
                throw new Error(`Declared output \`${name}\` is missing`);
            }
            preparedOutputs.push([name, outputs[name]]);
        }
        return Object.fromEntries(preparedOutputs);
    }

    async compute(inputs: Inputs, dynamicAttributes: DynamicAttributes = {}): Promise<Outputs> {
        const result = await this.runtimeVariant.compute(this.prepareInputs(inputs), {
            ...this.dynamicAttributeDefaults,
            ...dynamicAttributes,
        });
        return this.prepareOutputs(result);
    }
}
