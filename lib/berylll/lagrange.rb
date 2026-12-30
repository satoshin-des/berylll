# frozen_string_literal: true

require 'matrix'

module Berylll
  class Lagrange
    def initialize(basis)
      unless basis.is_a?(Basis)
        raise TypeError, "expected Basis, got #{basis.class}"
      end
      
      if basis.get_basis.row_count != 2
        raise ArgumentError, "Lagrange basis reduction only can be applied to 2-dimensional lattice"
      end

      @basis = basis
      @n = @basis.get_basis.row_count
      @m = @basis.get_basis.column_count
    end

    def each
      if @basis.squared_norm(0) > @basis.squared_norm(1)
        @basis.swap(0, 1)
      end
      
      while true
        q = (@basis.inner_product(0, 1).to_f / @basis.squared_norm(0).to_f).round
        @basis.axpy(-q, 0, 1)
        @basis.swap(0, 1)
        yield @basis if block_given?
        if @basis.squared_norm(0) >= @basis.squared_norm(1)
          break
        end
      end
      @basis.swap(0, 1)
    end

    def reduce(&block)
      each(&block)
    end
  end
end
