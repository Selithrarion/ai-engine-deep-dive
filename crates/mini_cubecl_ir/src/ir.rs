#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Elem {
    F32,
    U32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Type {
    Scalar(Elem),
    Vector(u8, Elem),
    Array(Box<Type>),
    Bool,
}

#[derive(Debug, Clone, Copy)]
pub enum Const {
    F32(f32),
    U32(u32),
}

#[derive(Debug, Clone, Copy)]
pub enum BuiltIn {
    /// @builtin(global_invocation_id)
    GlobalInvocationId,
    LocalInvocationId,
    WorkgroupId,
    NumWorkgroups,
    LocalInvocationIndex,
    CubeDim,
}

#[derive(Debug, Clone, Copy)]
pub enum VariableKind {
    Local,
    GlobalInputArray(u16),
    GlobalOutputArray(u16),
    BuiltIn(BuiltIn),
    Workgroup(u16),
    Constant,
}

#[derive(Debug, Clone)]
pub struct Variable {
    pub id: usize,
    pub ty: Type,
    pub kind: VariableKind,
}

#[derive(Debug, Clone)]
pub enum Operation {
    Copy {
        var: Variable,
    },
    Add {
        lhs: Variable,
        rhs: Variable,
        out: Variable,
    },
    Mul {
        lhs: Variable,
        rhs: Variable,
        out: Variable,
    },
    Sub {
        lhs: Variable,
        rhs: Variable,
        out: Variable,
    },
    Div {
        lhs: Variable,
        rhs: Variable,
        out: Variable,
    },

    Not {
        expr: Variable,
        out: Variable,
    },
    Neg {
        expr: Variable,
        out: Variable,
    },

    Equal {
        lhs: Variable,
        rhs: Variable,
        out: Variable,
    },
    Less {
        lhs: Variable,
        rhs: Variable,
        out: Variable,
    },
    // TODO: add Greater, LessEqual, GreaterEqual, NotEqual
    If(If),
    IfElse(IfElse),
    Loop(Scope),
    For(ForLoop),
    Return,
    ReturnValue {
        value: Variable,
    },
    Break,
    Continue,

    LoadConstant {
        value: Const,
        out: Variable,
    },

    ReadGlobal {
        array: Variable,
        index: Variable,
        out: Variable,
    },
    ReadWorkgroup {
        array: Variable,
        index: Variable,
        out: Variable,
    },
    WriteWorkgroup {
        array: Variable,
        index: Variable,
        value: Variable,
    },
    WriteGlobal {
        array: Variable,
        index: Variable,
        value: Variable,
    },
    Len {
        array: Variable,
        out: Variable,
    },
    Extract {
        vector: Variable,
        index: u8,
        out: Variable,
    },
    WorkgroupBarrier,

    Cast {
        expr: Variable,
        ty: Type,
        out: Variable,
    },
}

#[derive(Debug, Clone)]
pub struct Instruction {
    pub operation: Operation,
    pub out: Option<Variable>,
}

#[derive(Debug, Clone, Default)]
pub struct Scope {
    pub operations: Vec<Instruction>,
    // pub const_arrays: Vec<(Variable, Vec<Variable>)>,
    // pub allocator: Allocator,
}

#[derive(Debug, Clone)]
pub struct If {
    pub cond: Variable,
    pub scope: Scope,
}

#[derive(Debug, Clone)]
pub struct IfElse {
    pub cond: Variable,
    pub scope_if: Scope,
    pub scope_else: Scope,
}

#[derive(Debug, Clone)]
pub struct ForLoop {
    pub start: Variable,
    pub end: Variable,
    pub loop_var: Variable,
    pub scope: Scope,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Visibility {
    Read,
    ReadWrite,
}

#[derive(Debug, Clone)]
pub struct BufferBinding {
    pub ty: Type,
    pub visibility: Visibility,
}

#[derive(Debug, Clone)]
pub struct ScalarBinding {
    pub ty: Type,
}

#[derive(Debug, Clone, Default)]
pub struct KernelDefinition {
    pub buffers: Vec<BufferBinding>,
    pub scalars: Vec<ScalarBinding>,
    pub body: Scope,
    pub cube_dim: CubeDim,
    pub options: KernelOptions,
    pub workgroup_mem: Vec<(Type, u32)>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CubeDim {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

impl CubeDim {
    pub fn new_1d(x: u32) -> Self {
        Self { x, y: 1, z: 1 }
    }
}

#[derive(Debug, Clone, Default)]
pub struct KernelOptions {
    pub kernel_name: String,
    // pub debug_symbols: bool,
}
