use crate::ir::{
    BufferBinding, BuiltIn, Const, CubeDim, Elem, ForLoop, If, IfElse, Instruction,
    KernelDefinition, KernelOptions, Operation, ScalarBinding, Scope, Type, Variable, VariableKind,
    Visibility,
};

pub struct IRBuilder {
    scope: Scope,
    buffers: Vec<BufferBinding>,
    scalars: Vec<ScalarBinding>,
    workgroup_mem: Vec<(Type, u32)>,
    counter: usize,
}

impl IRBuilder {
    pub fn new() -> Self {
        Self {
            scope: Scope::default(),
            buffers: Vec::new(),
            scalars: Vec::new(),
            workgroup_mem: Vec::new(),
            counter: 0,
        }
    }

    fn next_id(&mut self) -> usize {
        let id = self.counter;
        self.counter += 1;
        id
    }

    pub fn input_array(&mut self, elem: Elem) -> Variable {
        let index = self.buffers.len() as u16;
        let ty = Type::Array(Box::new(Type::Scalar(elem)));
        self.buffers.push(BufferBinding {
            ty: ty.clone(),
            visibility: Visibility::Read,
        });

        Variable {
            id: self.next_id(),
            ty,
            kind: VariableKind::GlobalInputArray(index),
        }
    }

    pub fn output_array(&mut self, elem: Elem) -> Variable {
        let index = self.buffers.len() as u16;
        let ty = Type::Array(Box::new(Type::Scalar(elem)));
        self.buffers.push(BufferBinding {
            ty: ty.clone(),
            visibility: Visibility::ReadWrite,
        });

        Variable {
            id: self.next_id(),
            ty,
            kind: VariableKind::GlobalOutputArray(index),
        }
    }

    pub fn get_builtin(&mut self, builtin: BuiltIn) -> Variable {
        let ty = match builtin {
            BuiltIn::GlobalInvocationId
            | BuiltIn::LocalInvocationId
            | BuiltIn::WorkgroupId
            | BuiltIn::NumWorkgroups
            | BuiltIn::CubeDim => Type::Vector(3, Elem::U32),
            BuiltIn::LocalInvocationIndex => Type::Scalar(Elem::U32),
        };

        Variable {
            id: self.next_id(),
            ty,
            kind: VariableKind::BuiltIn(builtin),
        }
    }

    fn new_local(&mut self, ty: Type) -> Variable {
        Variable {
            id: self.next_id(),
            ty,
            kind: VariableKind::Local,
        }
    }

    pub fn add(&mut self, lhs: Variable, rhs: Variable) -> Variable {
        assert_eq!(lhs.ty, rhs.ty, "add requires variables of the same type");

        let out = self.new_local(lhs.ty.clone());
        let instruction = Instruction {
            operation: Operation::Add {
                lhs,
                rhs,
                out: out.clone(),
            },
            out: Some(out.clone()),
        };
        self.scope.operations.push(instruction);
        out
    }

    pub fn sub(&mut self, lhs: Variable, rhs: Variable) -> Variable {
        assert_eq!(lhs.ty, rhs.ty, "sub requires variables of the same type");

        let out = self.new_local(lhs.ty.clone());
        let instruction = Instruction {
            operation: Operation::Sub {
                lhs,
                rhs,
                out: out.clone(),
            },
            out: Some(out.clone()),
        };
        self.scope.operations.push(instruction);
        out
    }

    pub fn mul(&mut self, lhs: Variable, rhs: Variable) -> Variable {
        assert_eq!(lhs.ty, rhs.ty, "mul requires variables of the same type");

        let out = self.new_local(lhs.ty.clone());
        let instruction = Instruction {
            operation: Operation::Mul {
                lhs,
                rhs,
                out: out.clone(),
            },
            out: Some(out.clone()),
        };
        self.scope.operations.push(instruction);
        out
    }

    pub fn div(&mut self, lhs: Variable, rhs: Variable) -> Variable {
        assert_eq!(lhs.ty, rhs.ty, "div requires variables of the same type");

        let out = self.new_local(lhs.ty.clone());
        let instruction = Instruction {
            operation: Operation::Div {
                lhs,
                rhs,
                out: out.clone(),
            },
            out: Some(out.clone()),
        };
        self.scope.operations.push(instruction);
        out
    }

    pub fn less_than(&mut self, lhs: Variable, rhs: Variable) -> Variable {
        assert_eq!(
            lhs.ty, rhs.ty,
            "less_than requires variables of the same type"
        );
        assert!(
            matches!(lhs.ty, Type::Scalar(_)),
            "less_than currently only supports scalar types"
        );

        let out = self.new_local(Type::Bool);
        let instruction = Instruction {
            operation: Operation::Less {
                lhs,
                rhs,
                out: out.clone(),
            },
            out: Some(out.clone()),
        };
        self.scope.operations.push(instruction);
        out
    }

    pub fn neg(&mut self, expr: Variable) -> Variable {
        assert!(
            matches!(expr.ty, Type::Scalar(_)),
            "negation currently only supports scalar types"
        );
        let out = self.new_local(expr.ty.clone());
        let instruction = Instruction {
            operation: Operation::Neg {
                expr,
                out: out.clone(),
            },
            out: Some(out.clone()),
        };
        self.scope.operations.push(instruction);
        out
    }

    pub fn not(&mut self, expr: Variable) -> Variable {
        assert_eq!(
            expr.ty,
            Type::Bool,
            "not operator requires a boolean variable"
        );
        let out = self.new_local(Type::Bool);
        let instruction = Instruction {
            operation: Operation::Not {
                expr,
                out: out.clone(),
            },
            out: Some(out.clone()),
        };
        self.scope.operations.push(instruction);
        out
    }

    pub fn constant_f32(&mut self, value: f32) -> Variable {
        let out = self.new_local(Type::Scalar(Elem::F32));
        let instruction = Instruction {
            operation: Operation::LoadConstant {
                value: Const::F32(value),
                out: out.clone(),
            },
            out: Some(out.clone()),
        };
        self.scope.operations.push(instruction);
        out
    }

    pub fn constant_u32(&mut self, value: u32) -> Variable {
        let out = self.new_local(Type::Scalar(Elem::U32));
        let instruction = Instruction {
            operation: Operation::LoadConstant {
                value: Const::U32(value),
                out: out.clone(),
            },
            out: Some(out.clone()),
        };
        self.scope.operations.push(instruction);
        out
    }

    pub fn cast(&mut self, expr: Variable, ty: Type) -> Variable {
        let out_ty = ty;
        let out = self.new_local(out_ty.clone());
        let instruction = Instruction {
            operation: Operation::Cast {
                expr,
                ty: out_ty.clone(),
                out: out.clone(),
            },
            out: Some(out.clone()),
        };
        self.scope.operations.push(instruction);
        out
    }

    pub fn read_global(&mut self, array: Variable, index: Variable) -> Variable {
        assert_eq!(
            index.ty,
            Type::Scalar(Elem::U32),
            "array index must be a u32 scalar"
        );
        let elem_ty = match &array.ty {
            Type::Array(elem) => elem.as_ref().clone(),
            _ => panic!("read_global expects an array type"),
        };
        let out = self.new_local(elem_ty);
        let instruction = Instruction {
            operation: Operation::ReadGlobal {
                array,
                index,
                out: out.clone(),
            },
            out: Some(out.clone()),
        };
        self.scope.operations.push(instruction);
        out
    }

    pub fn extract(&mut self, vector: Variable, index: u8) -> Variable {
        let elem_ty = match vector.ty {
            Type::Vector(_, elem) => Type::Scalar(elem),
            _ => panic!("extract expects a vector type"),
        };
        let out = self.new_local(elem_ty);
        let instruction = Instruction {
            operation: Operation::Extract {
                vector,
                index,
                out: out.clone(),
            },
            out: Some(out.clone()),
        };
        self.scope.operations.push(instruction);
        out
    }

    pub fn len(&mut self, array: Variable) -> Variable {
        assert!(
            matches!(array.ty, Type::Array(_)),
            "len expects an array type"
        );
        let out = self.new_local(Type::Scalar(Elem::U32));
        let instruction = Instruction {
            operation: Operation::Len {
                array,
                out: out.clone(),
            },
            out: Some(out.clone()),
        };
        self.scope.operations.push(instruction);
        out
    }

    pub fn shared_memory(&mut self, size: u32, elem: Elem) -> Variable {
        let index = self.workgroup_mem.len() as u16;
        let ty = Type::Array(Box::new(Type::Scalar(elem)));
        self.workgroup_mem.push((ty.clone(), size));

        Variable {
            id: self.next_id(),
            ty,
            kind: VariableKind::Workgroup(index),
        }
    }

    pub fn read_workgroup(&mut self, array: Variable, index: Variable) -> Variable {
        assert_eq!(
            index.ty,
            Type::Scalar(Elem::U32),
            "workgroup array index must be a u32 scalar"
        );
        let elem_ty = match &array.ty {
            Type::Array(elem) => elem.as_ref().clone(),
            _ => panic!("read_workgroup expects an array type"),
        };
        let out = self.new_local(elem_ty);
        let instruction = Instruction {
            operation: Operation::ReadWorkgroup {
                array,
                index,
                out: out.clone(),
            },
            out: Some(out.clone()),
        };
        self.scope.operations.push(instruction);
        out
    }

    pub fn write_workgroup(&mut self, array: Variable, index: Variable, value: Variable) {
        assert_eq!(
            index.ty,
            Type::Scalar(Elem::U32),
            "workgroup array index must be a u32 scalar"
        );
        if let Type::Array(elem_ty) = &array.ty {
            assert_eq!(
                *elem_ty.as_ref(),
                value.ty,
                "type mismatch: trying to write a value with the wrong type into a workgroup array"
            );
        } else {
            panic!("write_workgroup expects an array type");
        }

        let instruction = Instruction {
            operation: Operation::WriteWorkgroup {
                array,
                index,
                value,
            },
            out: None,
        };
        self.scope.operations.push(instruction);
    }

    pub fn break_(&mut self) {
        let instruction = Instruction {
            operation: Operation::Break,
            out: None,
        };
        self.scope.operations.push(instruction);
    }

    pub fn continue_(&mut self) {
        let instruction = Instruction {
            operation: Operation::Continue,
            out: None,
        };
        self.scope.operations.push(instruction);
    }

    pub fn write_global(&mut self, array: Variable, index: Variable, value: Variable) {
        assert_eq!(
            index.ty,
            Type::Scalar(Elem::U32),
            "array index must be a u32 scalar"
        );
        if let Type::Array(elem_ty) = &array.ty {
            assert_eq!(
                *elem_ty.as_ref(),
                value.ty,
                "type mismatch: trying to write a value with the wrong type into an array"
            );
        } else {
            panic!("write_global expects an array type");
        }

        let instruction = Instruction {
            operation: Operation::WriteGlobal {
                array,
                index,
                value,
            },
            out: None,
        };
        self.scope.operations.push(instruction);
    }

    pub fn if_stmt<F>(&mut self, cond: Variable, then_fn: F)
    where
        F: FnOnce(&mut IRBuilder),
    {
        let mut scope_if = Scope::default();
        std::mem::swap(&mut self.scope, &mut scope_if);
        then_fn(self);
        std::mem::swap(&mut self.scope, &mut scope_if);

        let op = Operation::If(If {
            cond,
            scope: scope_if,
        });
        self.scope.operations.push(Instruction {
            operation: op,
            out: None,
        });
    }

    pub fn if_else<F, E>(&mut self, cond: Variable, then_fn: F, else_fn: E)
    where
        F: FnOnce(&mut IRBuilder),
        E: FnOnce(&mut IRBuilder),
    {
        let mut scope_if = Scope::default();
        std::mem::swap(&mut self.scope, &mut scope_if);
        then_fn(self);
        std::mem::swap(&mut self.scope, &mut scope_if);

        let mut scope_else = Scope::default();
        std::mem::swap(&mut self.scope, &mut scope_else);
        else_fn(self);
        std::mem::swap(&mut self.scope, &mut scope_else);

        let op = Operation::IfElse(IfElse {
            cond,
            scope_if,
            scope_else,
        });

        let instruction = Instruction {
            operation: op,
            out: None,
        };
        self.scope.operations.push(instruction);
    }

    pub fn loop_stmt<F>(&mut self, body_fn: F)
    where
        F: FnOnce(&mut IRBuilder),
    {
        let mut scope_body = Scope::default();
        std::mem::swap(&mut self.scope, &mut scope_body);
        body_fn(self);
        std::mem::swap(&mut self.scope, &mut scope_body);

        let op = Operation::Loop(scope_body);
        self.scope.operations.push(Instruction {
            operation: op,
            out: None,
        });
    }

    pub fn for_loop<F>(&mut self, start: Variable, end: Variable, body_fn: F)
    where
        F: FnOnce(&mut IRBuilder, Variable),
    {
        assert_eq!(
            start.ty, end.ty,
            "for loop start and end must have the same type"
        );
        assert!(
            matches!(start.ty, Type::Scalar(_)),
            "for loop currently only supports scalar ranges"
        );

        let loop_var = self.new_local(start.ty.clone());

        let mut scope_body = Scope::default();
        std::mem::swap(&mut self.scope, &mut scope_body);
        body_fn(self, loop_var.clone());
        std::mem::swap(&mut self.scope, &mut scope_body);

        let op = Operation::For(ForLoop {
            start,
            end,
            loop_var,
            scope: scope_body,
        });
        self.scope.operations.push(Instruction {
            operation: op,
            out: None,
        });
    }

    pub fn return_(&mut self) {
        let instruction = Instruction {
            operation: Operation::Return,
            out: None,
        };
        self.scope.operations.push(instruction);
    }

    pub fn return_value(&mut self, value: Variable) {
        // TODO: check that the return value's type matches the function's signature
        let instruction = Instruction {
            operation: Operation::ReturnValue { value },
            out: None,
        };
        self.scope.operations.push(instruction);
    }

    pub fn workgroup_barrier(&mut self) {
        let instruction = Instruction {
            operation: Operation::WorkgroupBarrier,
            out: None,
        };
        self.scope.operations.push(instruction);
    }

    pub fn finish(mut self, cube_dim: CubeDim, options: KernelOptions) -> KernelDefinition {
        KernelDefinition {
            buffers: self.buffers,
            scalars: self.scalars,
            body: self.scope,
            cube_dim,
            options,
            workgroup_mem: self.workgroup_mem.drain(..).collect(),
        }
    }
}
